@echo off
chcp 65001 >nul
setlocal disabledelayedexpansion

REM =========================================
REM   DeepBlue RAG 系统一键部署脚本 (Windows)
REM =========================================

echo ========================================
echo    DeepBlue RAG 系统一键部署
echo ========================================
echo.

cd /d "%~dp0" || exit /b 1
if /i not "%~1"=="--confirm-isolated" (
    echo 后端会自动迁移。旧数据先做一致快照备份，核实为新环境或隔离副本后再加 --confirm-isolated。
    exit /b 1
)

REM 步骤 1: 检查 Docker
echo [1/6] 检查 Docker 环境...

where docker >nul 2>&1
if %errorlevel% neq 0 (
    echo ✗ 未检测到 Docker，请先安装 Docker Desktop
    echo.
    echo 下载地址: https://www.docker.com/products/docker-desktop
    pause
    exit /b 1
)

docker compose version
if %errorlevel% neq 0 (
    echo 请安装支持 up --wait 的 Docker Compose 插件
    pause
    exit /b 1
)

echo ✓ Docker 环境检查通过
docker --version
echo.

REM 步骤 2: 检查环境变量
echo [2/6] 检查环境变量...

if not exist .env (
    echo ✗ 未找到 .env 文件
    if exist .env.example (
        copy .env.example .env >nul
        echo ℹ 已从 .env.example 创建 .env 文件
        echo 请配置独立的 COMPOSE_PROJECT_NAME 和 POSTGRES_PASSWORD，核实隔离后再运行
        pause
        exit /b 1
    ) else (
        echo 请创建 .env 并配置隔离环境的项目名和数据库密码
        pause
        exit /b 1
    )
)

echo ✓ 环境变量文件已存在
echo.

REM 步骤 3: 创建必要目录
echo [3/6] 创建数据目录...

if not exist chroma_db mkdir chroma_db
if not exist data\documents mkdir data\documents
if not exist data\originals mkdir data\originals
if not exist data\originals\ exit /b 1
if not exist logs mkdir logs
if not exist models mkdir models

echo ✓ 数据目录创建完成
echo.

REM 步骤 4: 构建镜像
echo [4/6] 构建 Docker 镜像...
echo.

docker compose build --no-cache
if %errorlevel% neq 0 (
    echo ✗ 镜像构建失败
    pause
    exit /b 1
)

echo ✓ 镜像构建完成
echo.

REM 步骤 5: 后端镜像负责迁移，Compose 等待 /health 就绪。
echo [5/6] 等待数据库迁移和服务就绪...
docker compose up -d --wait --wait-timeout 240
if %errorlevel% neq 0 (
    echo 迁移或启动失败，或等待超时。请检查 docker compose logs backend
    exit /b 1
)

echo [6/6] 服务已就绪
echo.

REM =========================================
REM 部署成功
REM =========================================

echo ========================================
echo    🎉 部署成功！
echo ========================================
echo.
echo 📡 前端地址: http://localhost
echo 📡 后端API:  http://localhost:8000
echo 📚 API文档:  http://localhost:8000/docs
echo.
echo 常用命令:
echo   查看日志:   docker compose logs -f
echo   停止服务:   docker compose down
echo   查看状态:   docker compose ps
echo.
echo 数据目录:
echo   向量数据库:  .\chroma_db\
echo   上传文档:    .\data\documents\
echo   文档原件:    .\data\originals\
echo   系统日志:    .\logs\
echo.
echo 按任意键退出（服务将继续在后台运行）
pause >nul
