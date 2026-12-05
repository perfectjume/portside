@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not "%~1"=="" if /i not "%~1"=="pareto-residency" (
  echo Usage: Play-Portside.cmd pareto-residency 1>&2
  exit /b 2
)
if not defined PORTSIDE_GAME_DIR set "PORTSIDE_GAME_DIR=%~dp0..\GTA6.Xbox.v1.0.2.1"
if not exist "%PORTSIDE_GAME_DIR%\game_scarlett_master.exe" (
  echo Set PORTSIDE_GAME_DIR to your own dump folder containing game_scarlett_master.exe. 1>&2
  exit /b 2
)
set "runner=%~dp0portside-3d-rtx-pareto-residency.exe"
if not exist "%runner%" set "runner=%~dp0target\release\portside-runtime.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p portside. 1>&2
  exit /b 2
)
if not defined PORTSIDE_AMBIENT_AIR set "PORTSIDE_AMBIENT_AIR=1.5"
if not defined PORTSIDE_CACHE_DIR set "PORTSIDE_CACHE_DIR=%LOCALAPPDATA%\Portside\cache-pareto"
if not defined PORTSIDE_TEXTURE_NO_WAIT set "PORTSIDE_TEXTURE_NO_WAIT=1"
if not defined PORTSIDE_RELAY set "PORTSIDE_RELAY=2"
if not defined PORTSIDE_WIDE_BACK set "PORTSIDE_WIDE_BACK=1"
if not defined PORTSIDE_CARD_REHASH_RUNS set "PORTSIDE_CARD_REHASH_RUNS=1"
if not defined PORTSIDE_JOIN_COPIES set "PORTSIDE_JOIN_COPIES=1"
if not defined PORTSIDE_INDIRECT_WINDOW set "PORTSIDE_INDIRECT_WINDOW=1"
if not defined PORTSIDE_RELAY_COPY set "PORTSIDE_RELAY_COPY=1"
if not defined PORTSIDE_CARD_STEPS set "PORTSIDE_CARD_STEPS=2"
if not defined PORTSIDE_INDIRECT_BATCH set "PORTSIDE_INDIRECT_BATCH=2"
if not defined PORTSIDE_MAP_THREADS set "PORTSIDE_MAP_THREADS=1"
if not defined PORTSIDE_CARD_AWAKE set "PORTSIDE_CARD_AWAKE=1"
if not defined PORTSIDE_SHOW_AFTER set "PORTSIDE_SHOW_AFTER=1"
if not defined PORTSIDE_AMBIENT set "PORTSIDE_AMBIENT=0.8"
if not defined PORTSIDE_THIN set "PORTSIDE_THIN=1"
if not defined PORTSIDE_JOIN_PARTS set "PORTSIDE_JOIN_PARTS=8"
if not defined PORTSIDE_UPLOAD_AHEAD set "PORTSIDE_UPLOAD_AHEAD=1"
if not defined PORTSIDE_LEVELS_ON_DEMAND set "PORTSIDE_LEVELS_ON_DEMAND=1"
if not defined PORTSIDE_CARD_BUFFERS_MIN_KB set "PORTSIDE_CARD_BUFFERS_MIN_KB=64"
if not defined PORTSIDE_LOG if not defined RUST_LOG set "PORTSIDE_LOG=warn"
"%runner%" run "%PORTSIDE_GAME_DIR%\game_scarlett_master.exe" --console series-s --execute
exit /b %errorlevel%
