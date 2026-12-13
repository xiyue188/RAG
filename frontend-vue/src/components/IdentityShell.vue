<template>
  <div class="tide" :data-look="look" :data-illustrated="illustrated" :class="{ compact: phase === 'private' }">
    <header>
      <div id="logo" class="logo">
        <svg class="brand" aria-hidden="true" viewBox="0 0 48 48">
          <path fill="var(--sun)" d="M16 15a9 9 0 1 1 17-4q-5 1-10 7z" />
          <path fill="var(--blue)" d="M2 11c9 0 14 3 21 10C29 14 35 8 46 8v14c-9 0-17 4-23 11C17 26 10 22 2 22z" />
          <path fill="var(--fold)" d="M24 22Q34 10 46 8v6q-13 1-22 13z" />
          <path fill="var(--spine)" d="M2 25c8 0 16 5 21 11 7-8 15-11 23-11v8c-10 0-17 4-23 11C17 37 10 33 2 33Z" />
        </svg>
        <span class="wordmark">DeepBlue<span> Brain</span></span>
      </div>
      <bdi v-if="phase === 'private'" class="account" :title="username">{{ username }}</bdi>
      <button id="palette" type="button" aria-label="工作区外观" title="工作区外观"
        aria-haspopup="dialog" @click="appearanceBox?.showModal()">
        <Palette aria-hidden="true" /><span id="appearance">{{ look === 'atlas' ? '海图蓝' : '松墨绿' }}</span>
      </button>
      <button v-if="phase === 'private'" id="logout" ref="logout" type="button" aria-haspopup="dialog"
        title="退出登录" aria-label="退出登录" @click="logoutBox?.showModal()">
        <LogOut aria-hidden="true" /><span>退出登录</span>
      </button>
    </header>

    <div v-if="username && (phase === 'private' || phase === 'checking' || phase === 'unavailable')"
      v-show="phase === 'private'" id="workspace" :key="username" :inert="phase !== 'private'">
      <slot />
    </div>
    <main v-if="phase !== 'private'">
      <canvas v-show="illustrated && hasCanvas" :key="look" id="print" ref="plate"
        width="1080" height="412" aria-hidden="true" />
      <section v-if="phase === 'login' || signingIn" id="access">
        <h1 id="heading">欢迎回来</h1>
        <div class="caption" lang="en">DeepBlue Brain</div>
        <p id="notice" role="status">{{ notice }}</p>
        <form id="login" novalidate :aria-busy="signingIn" @submit.prevent="submit" @input="clearFeedback">
          <label for="username">账号</label>
          <div class="input">
            <UserRound aria-hidden="true" />
            <input id="username" ref="account" required maxlength="64" autocapitalize="none" spellcheck="false"
              autocomplete="username" placeholder="请输入账号" :disabled="signingIn"
              :aria-invalid="invalid === 'username' || undefined" :aria-describedby="invalid === 'username' ? 'error' : undefined" />
          </div>
          <div class="row">
            <label for="password">密码</label>
            <button id="help" type="button" aria-haspopup="dialog" :disabled="signingIn"
              @click="helpBox?.showModal()">登录遇到问题？</button>
          </div>
          <div class="input">
            <LockKeyhole aria-hidden="true" />
            <input id="password" ref="password" required maxlength="128" :type="revealed ? 'text' : 'password'"
              autocomplete="current-password" placeholder="请输入密码" :disabled="signingIn" spellcheck="false" autocapitalize="none"
              :aria-invalid="invalid === 'password' || undefined" :aria-describedby="invalid === 'password' ? 'error' : undefined" />
            <button id="reveal" type="button" :disabled="signingIn" :aria-label="revealLabel" :title="revealLabel"
              @click="revealed = !revealed">
              <EyeOff v-if="revealed" aria-hidden="true" /><Eye v-else aria-hidden="true" />
            </button>
          </div>
          <p id="error" role="alert">{{ feedback }}</p>
          <button id="submit" class="primary wide" type="submit" :disabled="signingIn">
            <span>{{ signingIn ? '正在登录…' : '登录工作区' }}</span><ArrowRight aria-hidden="true" />
          </button>
        </form>
      </section>
      <section v-else-if="phase === 'locked' || phase === 'unavailable'" id="uncertain">
        <h1>{{ phase === 'locked' ? '尚未确认退出' : '暂时无法确认登录状态' }}</h1>
        <p role="alert">{{ error || notice || (phase === 'locked'
          ? '当前页面已锁定。连接恢复后，请重试退出。' : '请检查连接后重试。') }}</p>
        <button id="retry" ref="retry" type="button" class="primary wide" @click="emit('retry')">
          <RotateCcw aria-hidden="true" />{{ phase === 'locked' ? '重试退出' : '重试' }}
        </button>
      </section>
      <p v-else role="status">{{ phase === 'signing-out' ? '正在退出登录…' : '正在确认登录状态…' }}</p>
    </main>

    <dialog id="appearanceBox" ref="appearanceBox" aria-labelledby="themeTitle">
      <div class="row">
        <h2 id="themeTitle">工作区外观</h2>
        <button class="close" type="button" aria-label="关闭" @click="appearanceBox?.close()"><X aria-hidden="true" /></button>
      </div>
      <div class="themes">
        <button id="atlas" type="button" :aria-pressed="look === 'atlas'" @click="chooseLook('atlas')">海图蓝</button>
        <button id="pine" type="button" :aria-pressed="look === 'pine'" @click="chooseLook('pine')">松墨绿</button>
      </div>
      <label class="row" for="illustrated">手绘插画<input id="illustrated" v-model="illustrated" type="checkbox" /></label>
    </dialog>
    <dialog v-if="phase === 'login'" id="helpBox" ref="helpBox" aria-labelledby="helpTitle">
      <div class="row">
        <h2 id="helpTitle">登录帮助</h2>
        <button class="close" type="button" aria-label="关闭" @click="helpBox?.close()"><X aria-hidden="true" /></button>
      </div>
      <p>账号由工作区管理员开通。还没有账号或忘记密码时，请联系管理员。</p>
    </dialog>
    <dialog v-if="phase === 'private'" id="logoutBox" ref="logoutBox" aria-labelledby="logoutTitle">
      <h2 id="logoutTitle">退出当前账号？</h2>
      <p>这台设备上的工作区将关闭。下次访问时需要重新登录。</p>
      <div class="row end">
        <button class="close" type="button" autofocus @click="logoutBox?.close()">取消</button>
        <button id="confirm" class="primary" type="button" @click="confirmLogout">确认退出</button>
      </div>
    </dialog>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, useTemplateRef, watch } from 'vue';
import { ArrowRight, Eye, EyeOff, LockKeyhole, LogOut, Palette, RotateCcw, UserRound, X } from 'lucide-vue-next';
import { drawTidePlate } from '../assets/tidePlate';

const props = defineProps<{
  phase: 'checking' | 'login' | 'signing-in' | 'private' | 'signing-out' | 'locked' | 'unavailable';
  username: string;
  notice: string;
  error: string;
}>();
const emit = defineEmits<{
  login: [username: string, password: string];
  logout: [];
  retry: [];
}>();

const appearanceBox = useTemplateRef<HTMLDialogElement>('appearanceBox');
const helpBox = useTemplateRef<HTMLDialogElement>('helpBox');
const logoutBox = useTemplateRef<HTMLDialogElement>('logoutBox');
const plate = useTemplateRef<HTMLCanvasElement>('plate');
const look = ref<'atlas' | 'pine'>('atlas');
const illustrated = ref(true);
const hasCanvas = ref(true);

function chooseLook(theme: 'atlas' | 'pine') {
  look.value = theme;
  appearanceBox.value?.close();
}

// Grain needs one readback per new canvas. Hiding a plate keeps its pixels intact.
watch(plate, canvas => {
  if (canvas) hasCanvas.value = drawTidePlate(canvas, look.value);
}, { flush: 'post' });

const account = useTemplateRef<HTMLInputElement>('account');
const password = useTemplateRef<HTMLInputElement>('password');
const logout = useTemplateRef<HTMLButtonElement>('logout');
const retry = useTemplateRef<HTMLButtonElement>('retry');
const signingIn = computed(() => props.phase === 'signing-in');
const revealed = ref(false);
const revealLabel = computed(() => revealed.value ? '隐藏密码' : '显示密码');
const invalid = ref<'username' | 'password'>();
const feedback = ref(props.error);

function clearFeedback() {
  invalid.value = undefined;
  feedback.value = '';
}

function submit() {
  const usernameInput = account.value;
  const passwordInput = password.value;
  if (props.phase !== 'login' || !usernameInput || !passwordInput) return;
  clearFeedback();
  const name = usernameInput.value.trim();
  if (!name || !passwordInput.value) {
    invalid.value = name ? 'password' : 'username';
    feedback.value = name ? '请输入密码。' : '请输入账号。';
    (name ? passwordInput : usernameInput).focus();
    return;
  }
  revealed.value = false;
  emit('login', name, passwordInput.value);
  passwordInput.value = '';
}

function confirmLogout() {
  logoutBox.value?.close();
  emit('logout');
}

watch(() => props.username, () => logoutBox.value?.close());

watch([() => props.phase, () => props.error, () => props.notice], ([phase, error, notice]) => {
  appearanceBox.value?.close();
  helpBox.value?.close();
  revealed.value = false;
  clearFeedback();
  if (phase === 'login') {
    if (notice && account.value) account.value.value = '';
    if (password.value) password.value.value = '';
    feedback.value = error;
    if (error) password.value?.focus();
    else if (notice) account.value?.focus();
  } else if (phase === 'private') logout.value?.focus();
  else retry.value?.focus();
}, { flush: 'post' });
</script>

<style scoped src="../styles/tide.css"></style>
