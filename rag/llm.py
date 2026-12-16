"""
LLM 调用模块
支持多个 LLM 提供商（OpenAI, Anthropic, 智谱AI, 通义千问）
"""

import sys
from dataclasses import dataclass
from contextlib import contextmanager
from copy import copy
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    LLM_PROVIDER, SYSTEM_PROMPT, QUERY_TEMPLATE, NO_CONTEXT_TEMPLATE,
    LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_TIMEOUT,
    ANSWERABLE_MIN_RELEVANCE, RETRIEVAL_MIN_RELEVANCE,
    get_llm_config
)
from typing import Callable, Optional, List, Dict, Iterator, Tuple
import time
import functools
from .logger import get_logger
from .scoring import compute_relevance, has_relevance_signal

# 初始化logger
logger = get_logger(__name__)


@contextmanager
def _closing_stream(stream):
    """关闭本次响应，不关闭共享客户端；清理错误不能覆盖取消或原始失败。"""
    try:
        yield stream
    finally:
        try:
            close = getattr(stream, "close", None)
            if close is None:  # zhipuai 2.0.1 的 StreamResponse 只暴露底层响应。
                close = getattr(getattr(stream, "response", None), "close", None)
            if close is not None:
                close()
        except Exception:
            logger.warning("模型流关闭失败")


def _choice_text(stream, *, qwen=False) -> Iterator[str]:
    """三种 choices 协议都必须收到一次正常 stop，不能把裸 EOF 当成功。"""
    stopped = False
    with _closing_stream(stream):
        for chunk in stream:
            if qwen:
                if chunk.status_code != 200:
                    raise RuntimeError("模型请求失败")
                choices = chunk.output.choices
            else:
                choices = chunk.choices
                if choices == []:  # 用量统计帧没有正文，也不是终态。
                    continue
            if stopped or len(choices) != 1:
                raise RuntimeError("模型流返回了异常的回答分支")
            choice = choices[0]
            reason = choice.finish_reason
            if reason == "stop":
                stopped = True
            elif reason is not None and not (qwen and reason == "null"):
                raise RuntimeError("模型生成未正常结束")
            text = choice.message.content if qwen else choice.delta.content
            if text is not None:
                yield text
    if not stopped:
        raise RuntimeError("模型流缺少结束标记")


@dataclass(frozen=True)
class ContextAssessment:
    answerable: bool
    context: str
    top_relevance: Optional[float]
    selected_documents: Tuple[Dict, ...]
    reason: str
    score_basis: str


def context_thresholds() -> dict[str, float]:
    """Freeze this request's domain settings for generation and historical validation."""
    return dict(answerable_min=ANSWERABLE_MIN_RELEVANCE, context_min=RETRIEVAL_MIN_RELEVANCE)


def select_context_results(
    retrieval_results: List[Dict],
    answerable_min: Optional[float] = None,
    context_min: Optional[float] = None,
) -> ContextAssessment:
    """一次计算可答性、入选文档和实际上下文，供生成与引用共同消费。

    口径统一为 relevance ∈ [0,1] 越大越相关，由 rag.scoring 计算。
    无相关性分数的纯 BM25 结果继续信任检索排序。只有存在分数信号时
    才按阈值筛选；若最终没有任何上下文，必须走无资料路径。
    """
    if answerable_min is None:
        answerable_min = ANSWERABLE_MIN_RELEVANCE
    if context_min is None:
        context_min = RETRIEVAL_MIN_RELEVANCE

    decision = select_context_v1(retrieval_results, answerable_min, context_min)
    if not decision.answerable:
        return decision
    context_parts = []
    for i, result in enumerate(decision.selected_documents, 1):
        meta = result.get('metadata', {})
        context_parts.append(
            f"[文档 {i}] 来源: {meta.get('category', 'unknown')}/{meta.get('file', 'unknown')}\n"
            f"内容: {result['document']}\n"
        )
    return ContextAssessment(True, "\n".join(context_parts), decision.top_relevance,
                             decision.selected_documents, decision.reason, decision.score_basis)


def select_context_v1(retrieval_results: List[Dict], answerable_min: float, context_min: float) -> ContextAssessment:
    """Apply explicit cutoffs to scores only. Replay never needs the document bodies."""
    if not retrieval_results:
        return ContextAssessment(False, "", None, (), "no_results", "none")

    def relevance_of(result: Dict) -> float:
        value = result.get('relevance')
        return (value if not isinstance(value, bool) and isinstance(value, (int, float))
                else compute_relevance(result))

    top_relevance = max(relevance_of(r) for r in retrieval_results)

    # 无相关性信息时（如纯 BM25 检索，其分数无界故无 [0,1] 映射）
    # 不做阈值判断：全部 relevance 为 0.0，照常比较会拒绝所有查询。
    # 退化为信任检索层的排序。
    has_signal = any(has_relevance_signal(r) for r in retrieval_results)
    has_rerank_signal = any(
        not isinstance(r.get('rerank_logit'), bool)
        and isinstance(r.get('rerank_logit'), (int, float))
        for r in retrieval_results
    )
    has_cosine_signal = any(
        r.get('rerank_logit') is None
        and not isinstance(r.get('cosine_distance'), bool)
        and isinstance(r.get('cosine_distance'), (int, float))
        for r in retrieval_results
    )
    if has_rerank_signal and has_cosine_signal:
        score_basis = "mixed"
    elif has_rerank_signal:
        score_basis = "rerank"
    elif has_cosine_signal:
        score_basis = "cosine"
    else:
        score_basis = "none"

    if not has_signal:
        selected = tuple(retrieval_results)
        reason = "no_relevance_signal"
    else:
        if top_relevance < answerable_min:
            return ContextAssessment(False, "", top_relevance, (), "below_answerable_min", score_basis)
        selected = tuple(r for r in retrieval_results if relevance_of(r) >= context_min)
        if not selected:
            return ContextAssessment(False, "", top_relevance, (), "empty_context", score_basis)
        reason = "selected"

    return ContextAssessment(True, "", top_relevance, selected, reason, score_basis)


def assess_context(
    retrieval_results: List[Dict],
    answerable_min: Optional[float] = None,
    context_min: Optional[float] = None,
) -> Tuple[bool, str, Optional[float], int]:
    """兼容旧调用方的元组接口；判定与上下文筛选共用同一实现。"""
    assessment = select_context_results(retrieval_results, answerable_min, context_min)
    return (
        assessment.answerable,
        assessment.context,
        assessment.top_relevance,
        len(assessment.selected_documents),
    )


class LLMClient:
    """
    LLM 客户端
    封装多个 LLM 提供商的调用接口
    """

    _attempt_check: Optional[Callable[[], None]] = None

    def with_attempt_check(self, check: Callable[[], None]) -> "LLMClient":
        """复用配置与连接，仅在副本每次请求模型前同步检查，检查异常原样上抛。"""
        scoped = copy(self)
        scoped._attempt_check = check
        return scoped

    def __init__(self, provider: Optional[str] = None):
        """
        初始化 LLM 客户端

        参数:
            provider: str - LLM 提供商（openai/anthropic/zhipu/qwen）
        """
        self.provider = provider or LLM_PROVIDER
        self.config = get_llm_config()

        # 验证配置和依赖
        self._validate_config()

        # 根据提供商初始化客户端
        self.client = None
        self._init_client() 

    def _validate_config(self):
        """验证配置和依赖"""
        # 1. 验证 provider 是否支持
        supported_providers = ["openai", "anthropic", "zhipu", "qwen"]
        if self.provider not in supported_providers:
            raise ValueError(
                f"不支持的 LLM 提供商: {self.provider}\n"
                f"支持的提供商: {', '.join(supported_providers)}"
            )

        # 2. 验证 API Key 是否存在
        api_key = self.config.get("api_key")
        placeholder_values = {
            "your-api-key-here",
            "sk-your-openai-api-key-here",
            "sk-your-openai-key",
            "sk-your-openai-key-here",
            "sk-ant-your-anthropic-api-key-here",
            "your-zhipu-api-key-here",
            "your-zhipu-api-key",
            "your-key",
            "your-key-here",
            "sk-your-qwen-api-key-here",
        }
        if not api_key or api_key.strip().lower() in placeholder_values:
            raise ValueError(
                f"未配置 API Key\n"
                f"请在 .env 文件中设置 {self.provider.upper()}_API_KEY"
            )

        # 3. 验证依赖库是否已安装
        dependency_map = {
            "openai": "openai",
            "anthropic": "anthropic",
            "zhipu": "zhipuai",
            "qwen": "dashscope"
        }

        required_package = dependency_map[self.provider]
        try:
            __import__(required_package)
        except ImportError:
            raise ImportError(
                f"缺少依赖库: {required_package}\n"
                f"请运行: pip install {required_package}"
            )

    def _init_client(self):
        """初始化对应提供商的客户端"""
        logger.info(f"初始化 LLM 客户端: {self.provider}")

        if self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.config["api_key"],
                base_url=self.config.get("api_base")
            )

        elif self.provider == "anthropic":
            from anthropic import Anthropic
            self.client = Anthropic(
                api_key=self.config["api_key"]
            )

        elif self.provider == "zhipu":
            from zhipuai import ZhipuAI
            self.client = ZhipuAI(
                api_key=self.config["api_key"],
                timeout=LLM_TIMEOUT  # 2.0.1 的 create 接收 timeout 但未将它传给请求。
            )

        elif self.provider == "qwen":
            import dashscope
            dashscope.api_key = self.config["api_key"]
            self.client = dashscope

        else:
            raise ValueError(f"不支持的 LLM 提供商: {self.provider}")

        logger.info("LLM 客户端初始化完成")

    # ── 重试配置 ──────────────────────────────────────────────
    _RETRY_MAX = 3          # 含首次请求的总尝试次数
    _RETRY_DELAY = 2.0      # 初始等待秒数（指数退避：2s → 4s）
    # 触发重试的异常关键词
    _RETRY_KEYWORDS = ("10054", "ConnectError", "ConnectTimeout",
                       "Timeout", "connection", "handshake", "10061")

    def _is_retryable(self, exc: Exception) -> bool:
        """判断异常是否值得重试（网络抖动类）"""
        # 关闭 SDK 重试后，外层也要识别文案为 'Request timed out.' 的超时。
        if self._attempt_check is not None and self._is_transport_error(exc):
            return True
        msg = str(exc)
        return any(kw.lower() in msg.lower() for kw in self._RETRY_KEYWORDS)

    def _client_for_attempt(self, *, stream: bool = False):
        # 流式或需要逐次检查的请求只能由外层循环重试，不能改共享连接的设置。
        if not stream and self._attempt_check is None:
            return self.client
        with_options = getattr(self.client, "with_options", None)
        return with_options(max_retries=0) if with_options else self.client

    def _is_transport_error(self, exc: Exception) -> bool:
        """响应正文可能回显用户输入，不能通过异常文案决定是否重发。"""
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        if self.provider == "qwen":
            from requests import exceptions
            return isinstance(exc, (exceptions.ConnectionError, exceptions.Timeout))

        from httpx import NetworkError, TimeoutException
        if self.provider == "zhipu":
            from zhipuai import APITimeoutError
            return isinstance(exc, (NetworkError, TimeoutException, APITimeoutError))
        if self.provider == "anthropic":
            from anthropic import APIConnectionError
        else:
            from openai import APIConnectionError
        return isinstance(exc, (NetworkError, TimeoutException, APIConnectionError))

    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None) -> str:
        """
        生成回复（含自动重试）

        参数:
            prompt: str - 用户提示词
            system_prompt: str - 系统提示词（可选）
            temperature: float - 温度参数（可选）
            max_tokens: int - 最大 token 数（可选）

        返回:
            str - LLM 生成的回复
        """
        system_prompt = system_prompt or SYSTEM_PROMPT
        temperature = temperature if temperature is not None else LLM_TEMPERATURE
        max_tokens = max_tokens if max_tokens is not None else LLM_MAX_TOKENS

        dispatch = {
            "openai": functools.partial(self._generate_openai, prompt, system_prompt, temperature, max_tokens),
            "anthropic": functools.partial(self._generate_anthropic, prompt, system_prompt, temperature, max_tokens),
            "zhipu": functools.partial(self._generate_zhipu, prompt, system_prompt, temperature, max_tokens),
            "qwen": functools.partial(self._generate_qwen, prompt, system_prompt, temperature, max_tokens),
        }
        if self.provider not in dispatch:
            raise ValueError(f"不支持的提供商: {self.provider}")

        last_exc = None
        for attempt in range(1, self._RETRY_MAX + 1):
            if self._attempt_check is not None:
                self._attempt_check()
            try:
                return dispatch[self.provider]()
            except Exception as e:
                last_exc = e
                if self._is_retryable(e) and attempt < self._RETRY_MAX:
                    wait = self._RETRY_DELAY * (2 ** (attempt - 1))
                    logger.warning("LLM 调用失败（第 %d 次），%.0fs 后重试: %s", attempt, wait, type(e).__name__)
                    time.sleep(wait)
                else:
                    logger.error("LLM 调用失败（第 %d 次）: %s", attempt, type(e).__name__)
                    raise
        raise last_exc  # 永远不会到这里，为了类型检查

    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None,
                       temperature: Optional[float] = None,
                       max_tokens: Optional[int] = None) -> Iterator[str]:
        """
        流式生成回复。只在首次输出前重试临时连接错误，截断或空回答抛出异常。

        参数:
            prompt: str - 用户提示词
            system_prompt: str - 系统提示词（可选）
            temperature: float - 温度参数（可选）
            max_tokens: int - 最大 token 数（可选）

        返回:
            Iterator[str] - 生成的文本流
        """
        system_prompt = system_prompt or SYSTEM_PROMPT
        temperature = temperature if temperature is not None else LLM_TEMPERATURE
        max_tokens = max_tokens if max_tokens is not None else LLM_MAX_TOKENS

        stream_dispatch = {
            "openai": functools.partial(self._stream_openai, prompt, system_prompt, temperature, max_tokens),
            "anthropic": functools.partial(self._stream_anthropic, prompt, system_prompt, temperature, max_tokens),
            "zhipu": functools.partial(self._stream_zhipu, prompt, system_prompt, temperature, max_tokens),
            "qwen": functools.partial(self._stream_qwen, prompt, system_prompt, temperature, max_tokens),
        }
        if self.provider not in stream_dispatch:
            raise ValueError(f"不支持的提供商: {self.provider}")

        emitted = False
        has_text = False
        for attempt in range(1, self._RETRY_MAX + 1):
            if self._attempt_check is not None:
                self._attempt_check()
            try:
                with _closing_stream(stream_dispatch[self.provider]()) as stream:
                    for text in stream:
                        if not isinstance(text, str):
                            raise RuntimeError("模型流返回了非文本内容")
                        if not text:
                            continue
                        # 空格和换行也可能已被消费，不能在重试时重复拼接。
                        emitted = True
                        has_text = has_text or bool(text.strip())
                        yield text
                if not has_text:
                    raise RuntimeError("模型返回空回答")
                return
            except Exception as exc:
                if emitted or attempt == self._RETRY_MAX or not self._is_transport_error(exc):
                    break
                wait = self._RETRY_DELAY * (2 ** (attempt - 1))
                logger.warning("模型流首段前连接失败（第 %d 次），%.1fs 后重试", attempt, wait)
                time.sleep(wait)

        # 在 except 外抛出，避免 SDK 异常（可能含请求正文或密钥）进入上层异常链。
        logger.error("模型流生成失败，已输出片段: %s", emitted)
        raise RuntimeError("模型回答中断，请重试" if emitted else "模型未能生成有效回答，请重试")

    def _generate_openai(self, prompt, system_prompt, temperature, max_tokens):
        """OpenAI API 调用"""
        response = self._client_for_attempt().chat.completions.create(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_TIMEOUT
        )
        return response.choices[0].message.content

    def _stream_openai(self, prompt, system_prompt, temperature, max_tokens):
        """OpenAI API 流式调用"""
        stream = self._client_for_attempt(stream=True).chat.completions.create(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_TIMEOUT,
            stream=True
        )

        yield from _choice_text(stream)

    def _generate_anthropic(self, prompt, system_prompt, temperature, max_tokens):
        """Anthropic Claude API 调用"""
        response = self._client_for_attempt().messages.create(
            model=self.config["model"],
            system=system_prompt,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_TIMEOUT
        )
        return response.content[0].text

    def _stream_anthropic(self, prompt, system_prompt, temperature, max_tokens):
        """Anthropic Claude API 流式调用"""
        with self._client_for_attempt(stream=True).messages.stream(
            model=self.config["model"],
            system=system_prompt,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_TIMEOUT
        ) as stream:
            # text_stream 丢弃 message_stop；仅有 stop_reason 仍可能是半截流。
            reason = None
            stopped = False
            for event in stream:
                if stopped:
                    raise RuntimeError("模型终态后仍有数据")
                if event.type == "content_block_delta":
                    if reason is not None or event.delta.type != "text_delta":
                        raise RuntimeError("模型返回异常内容")
                    yield event.delta.text
                elif event.type == "message_delta":
                    if reason is not None:
                        raise RuntimeError("模型重复返回结束原因")
                    reason = event.delta.stop_reason
                elif event.type == "message_stop":
                    stopped = True
            if not stopped or reason not in ("end_turn", "stop_sequence"):
                raise RuntimeError("模型生成未正常结束")

    def _generate_zhipu(self, prompt, system_prompt, temperature, max_tokens):
        """智谱AI API 调用"""
        response = self._client_for_attempt().chat.completions.create(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content

    def _stream_zhipu(self, prompt, system_prompt, temperature, max_tokens):
        """智谱的流式请求与 OpenAI 使用相同的 chat.completions 接口。"""
        yield from self._stream_openai(prompt, system_prompt, temperature, max_tokens)

    def _generate_qwen(self, prompt, system_prompt, temperature, max_tokens):
        """通义千问 API 调用"""
        from dashscope import Generation

        response = Generation.call(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            result_format='message'
        )

        if response.status_code == 200:
            return response.output.choices[0].message.content
        else:
            raise Exception(f"API 调用失败: {response.message}")

    def _stream_qwen(self, prompt, system_prompt, temperature, max_tokens):
        """通义千问 API 流式调用"""
        from dashscope import Generation

        responses = Generation.call(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            result_format='message',
            incremental_output=True,
            request_timeout=LLM_TIMEOUT,
            stream=True
        )

        yield from _choice_text(responses, qwen=True)

    def answer_with_context(self, question: str, context: str,
                            template: Optional[str] = None,
                            conversation_context: Optional[str] = None) -> str:
        """
        基于上下文回答问题（RAG 核心方法）

        参数:
            question: str - 用户问题
            context: str - 检索到的上下文
            template: str - 提示词模板（可选）
            conversation_context: str - 对话历史（可选）

        返回:
            str - LLM 生成的答案
        """
        template = template or QUERY_TEMPLATE

        # 如果有对话历史，在prompt中包含
        if conversation_context:
            # 在context前添加对话历史
            full_prompt = f"""{conversation_context}

当前查询的文档内容：
{context}

用户当前问题：{question}

回答："""
        else:
            # 构建完整提示词
            full_prompt = template.format(context=context, question=question)

        # 调用 LLM
        answer = self.generate(full_prompt)

        return answer

    def answer_with_citations(
        self,
        question: str,
        documents: List[Dict],
        conversation_context: Optional[str] = None,
        format_style: str = "inline",
        mode: str = "inline"
    ) -> Dict:
        """
        带引用的答案生成（Phase 2：精细化溯源）

        参数:
            question: str - 用户问题
            documents: List[Dict] - 检索到的文档列表
            conversation_context: str - 对话历史（可选）
            format_style: str - 引用格式（inline/footnote）
            mode: str - 引用模式（inline内联标记/json）

        返回:
            Dict - 包含answer、citations、formatted_answer等
        """
        from .citation import CitationManager

        citation_mgr = CitationManager()

        # 构建引用prompt
        prompt = citation_mgr.build_citation_prompt(
            question,
            documents,
            conversation_context,
            mode=mode
        )

        # 调用LLM
        logger.info("生成带引用的答案...")
        response = self.generate(prompt)

        # 解析引用
        result = citation_mgr.parse_citation_response(response, documents, mode=mode)

        # 格式化引用（内联模式已经在parse时格式化）
        if not result.get('formatted_answer'):
            if result['parse_success'] and result['citations']:
                formatted = citation_mgr.format_answer_with_citations(
                    result['answer'],
                    result['citations'],
                    style=format_style
                )
                result['formatted_answer'] = formatted
            else:
                result['formatted_answer'] = result['answer']

        logger.info(f"引用生成完成：{len(result.get('citations', []))} 条引用")

        return result

    def answer_with_citations_stream(
        self,
        question: str,
        documents: List[Dict],
        conversation_context: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ):
        """
        带引用的答案生成（流式版本，使用内联标记模式）

        参数:
            question: str - 用户问题
            documents: List[Dict] - 检索到的文档列表
            conversation_context: str - 对话历史（可选）

        返回:
            生成器 - 先yield元信息，然后流式yield文本（含内联引用标记）
        """
        from .citation import CitationManager

        citation_mgr = CitationManager()

        # 构建内联标记模式的prompt
        prompt = citation_mgr.build_citation_prompt(
            question,
            documents,
            conversation_context,
            mode="inline"
        )

        # 先yield元信息（包含完整prompt）
        yield {
            'mode': 'with_citations',
            'citation_format': 'inline',
            'documents_count': len(documents),
            'full_prompt': prompt
        }

        # 流式调用LLM并实时输出
        logger.info("流式生成带引用的答案...")

        # 收集完整响应用于后处理
        full_response = ""
        with _closing_stream(self.stream_generate(prompt, system_prompt=system_prompt)) as stream:
            for token in stream:
                full_response += token
                yield token

        # 流式结束后，解析并yield引用信息
        result = citation_mgr.parse_inline_citations(full_response, documents)
        yield {
            'type': 'citation_meta',
            'citations': result.get('citations', []),
            'cited_count': result.get('cited_count', 0),
            'parse_success': result.get('parse_success', False)
        }

    def answer_with_context_stream(self, question: str, context: str,
                                   template: Optional[str] = None,
                                   conversation_context: Optional[str] = None,
                                   include_metadata: bool = False,
                                   system_prompt: Optional[str] = None) -> Iterator[str]:
        """
        基于上下文回答问题（RAG 核心方法 - 流式版本）

        参数:
            question: str - 用户问题
            context: str - 检索到的上下文
            template: str - 提示词模板（可选）
            conversation_context: str - 对话历史（可选）
            include_metadata: bool - 是否在开头yield元数据（包含full_prompt）

        返回:
            Iterator[str] - 生成的答案文本流
        """
        template = template or QUERY_TEMPLATE

        # 如果有对话历史，在prompt中包含
        if conversation_context:
            full_prompt = f"""{conversation_context}

当前查询的文档内容：
{context}

用户当前问题：{question}

回答："""
        else:
            # 构建完整提示词
            full_prompt = template.format(context=context, question=question)

        # 如果需要，先yield元数据
        if include_metadata:
            yield {
                'mode': 'with_context',
                'full_prompt': full_prompt
            }

        # 流式调用 LLM
        yield from self.stream_generate(full_prompt, system_prompt=system_prompt)

    def answer_without_context(self, question: str,
                               template: Optional[str] = None) -> str:
        """
        无上下文回答问题（使用 LLM 通用知识）

        参数:
            question: str - 用户问题
            template: str - 提示词模板（可选）

        返回:
            str - LLM 生成的答案
        """
        template = template or NO_CONTEXT_TEMPLATE

        # 构建提示词
        prompt = template.format(question=question)

        # 调用 LLM
        answer = self.generate(prompt)

        return answer

    def answer_without_context_stream(self, question: str,
                                      template: Optional[str] = None,
                                      include_metadata: bool = False) -> Iterator[str]:
        """
        无上下文回答问题（使用 LLM 通用知识 - 流式版本）

        参数:
            question: str - 用户问题
            template: str - 提示词模板（可选）
            include_metadata: bool - 是否在开头yield元数据（包含full_prompt）

        返回:
            Iterator[str] - 生成的答案文本流
        """
        template = template or NO_CONTEXT_TEMPLATE
        prompt = template.format(question=question)

        # 如果需要，先yield元数据
        if include_metadata:
            yield {
                'mode': 'without_context',
                'full_prompt': prompt
            }

        yield from self.stream_generate(prompt)

    def answer_smart(self, question: str, retrieval_results: List[Dict],
                    answerable_min: Optional[float] = None,
                    conversation_context: Optional[str] = None) -> Dict:
        """
        智能回答（基于检索相关性自动分流）

        参数:
            question: str - 用户问题
            retrieval_results: List[Dict] - 检索结果列表
            answerable_min: float - top1 相关性下限，低于此值走通用知识
                                    （默认 ANSWERABLE_MIN_RELEVANCE）
            conversation_context: str - 对话上下文（可选）

        返回:
            Dict - 包含答案和元信息:
                - answer: str - 回答内容
                - mode: str - 'with_context' / 'without_context'
                - top_relevance: float | None - 最高相关性（[0,1] 越大越相关）
                - relevant_docs_count: int - 进入上下文的文档数
        """
        is_answerable, context, top_relevance, relevant_count = assess_context(
            retrieval_results, answerable_min=answerable_min
        )

        if not is_answerable:
            if top_relevance is None:
                reason = '知识库中未找到相关文档'
            else:
                reason = f'文档相关度不足（top_relevance={top_relevance:.3f}）'
            return {
                'answer': self.answer_without_context(question),
                'mode': 'without_context',
                'top_relevance': top_relevance,
                'relevant_docs_count': 0,
                'reason': reason,
            }

        answer = self.answer_with_context(
            question, context, conversation_context=conversation_context
        )
        return {
            'answer': answer,
            'mode': 'with_context',
            'top_relevance': top_relevance,
            'relevant_docs_count': relevant_count,
            'reason': f'找到 {relevant_count} 个相关文档（top_relevance={top_relevance:.3f}）',
        }

    def answer_smart_stream(self, question: str, retrieval_results: List[Dict],
                           answerable_min: Optional[float] = None,
                           conversation_context: Optional[str] = None,
                           assessment: Optional[ContextAssessment] = None,
                           system_prompt: Optional[str] = None):
        """
        智能回答（基于检索置信度自动分流 - 流式版本）

        参数:
            question: str - 用户问题
            retrieval_results: List[Dict] - 检索结果列表
            answerable_min: float - top1 相关性下限，低于此值走通用知识
                                    （默认 ANSWERABLE_MIN_RELEVANCE）
            conversation_context: str - 对话上下文（可选）

        返回:
            生成器 - 首先 yield 元信息字典，然后 yield 答案文本流
        """
        assessment = assessment or select_context_results(
            retrieval_results, answerable_min=answerable_min
        )
        yield from self.answer_smart_selected_stream(
            question, assessment, conversation_context=conversation_context,
            system_prompt=system_prompt,
        )

    def answer_smart_selected_stream(
        self,
        question: str,
        assessment: ContextAssessment,
        conversation_context: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ):
        """Generate from an already selected context without re-evaluating candidates."""
        is_answerable = assessment.answerable
        context = assessment.context
        top_relevance = assessment.top_relevance
        relevant_count = len(assessment.selected_documents)

        if not is_answerable:
            full_prompt = NO_CONTEXT_TEMPLATE.format(question=question)
            if top_relevance is None:
                reason = '知识库中未找到相关文档'
            else:
                reason = f'文档相关度不足（top_relevance={top_relevance:.3f}）'

            yield {
                'mode': 'without_context',
                'top_relevance': top_relevance,
                'relevant_docs_count': 0,
                'reason': reason,
                'full_prompt': full_prompt
            }
            yield from self.answer_without_context_stream(question)
            return

        # 构建完整 prompt（同时回传前端 Prompt Inspector）
        if conversation_context:
            full_prompt = f"""{conversation_context}

当前查询的文档内容：
{context}

用户当前问题：{question}

回答："""
        else:
            full_prompt = QUERY_TEMPLATE.format(context=context, question=question)

        yield {
            'mode': 'with_context',
            'top_relevance': top_relevance,
            'relevant_docs_count': relevant_count,
            'reason': f'找到 {relevant_count} 个相关文档（top_relevance={top_relevance:.3f}）',
            'full_prompt': full_prompt
        }
        yield from self.answer_with_context_stream(
            question, context, conversation_context=conversation_context,
            system_prompt=system_prompt,
        )

if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("LLM 模块测试")
    print("=" * 70)

    # 检查环境变量
    import os
    from dotenv import load_dotenv

    load_dotenv()  # 加载 .env 文件

    print(f"\n当前 LLM 提供商: {LLM_PROVIDER}")

    # 初始化客户端
    try:
        llm = LLMClient()
        print(f"{llm}\n")

        # 测试基础生成
        print("测试1: 基础生成")
        print("-" * 70)

        prompt = "用一句话解释什么是 RAG 系统。"
        print(f"提示词: {prompt}\n")

        answer = llm.generate(prompt)
        print(f"回答: {answer}\n")

        # 测试 RAG 场景
        print("\n测试2: RAG 场景（带上下文）")
        print("-" * 70)

        print("注意：以下使用示例数据进行测试\n")

        context = """
        [文档 1] 来源: test/sample_policy.md
        内容: 这是一个示例政策文档。用于测试系统功能。
        包含规定和制度相关内容，实际使用时请替换为真实文档。
        """

        question = "文档中包含什么内容？"

        print(f"问题: {question}\n")
        print(f"上下文:\n{context}\n")

        answer = llm.answer_with_context(question, context)
        print(f"回答: {answer}\n")

        # 测试流式生成（可选）
        if LLM_PROVIDER == "openai":
            print("\n测试3: 流式生成")
            print("-" * 70)

            prompt = "用三句话介绍向量数据库。"
            print(f"提示词: {prompt}\n")
            print("回答: ", end="", flush=True)

            for token in llm.stream_generate(prompt):
                print(token, end="", flush=True)
                time.sleep(0.05)  # 模拟打字效果

            print("\n")

        print("\n✓ 测试完成")

    except ValueError as e:
        print(f"\n✗ 初始化失败: {e}")
        print("\n请检查：")
        print("  1. 是否设置了正确的 API Key（在 .env 文件中）")
        print("  2. LLM_PROVIDER 是否正确（openai/anthropic/zhipu/qwen）")
        print("  3. 是否安装了对应的依赖包")
