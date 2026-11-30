#!/bin/bash
# Meridian.app 빌드 — 파이썬 런타임까지 번들 안에 넣어 자립 실행되게 만든다.
set -euo pipefail
cd "$(dirname "$0")"

APP="dist/Meridian.app"
RES="$APP/Contents/Resources"

# 코드만 바뀐 경우엔 파이썬 런타임을 다시 깔 필요가 없다 (몇 초면 끝난다)
build_ui() {
  # Apple Silicon 맥은 macOS 11 이 최소 버전이라 arm64 배포 타겟의 하한이 11.0 이다.
  # 코드 자체는 10.15 에서도 컴파일되도록 맞춰 두었다(Sources/Compat.swift).
  #
  # Intel 맥까지 담은 universal 바이너리는 x86_64 용 Swift 호환성 라이브러리가
  # 있어야 하는데, Command Line Tools 에는 arm64 슬라이스만 들어 있다.
  # Xcode 가 설치된 환경에서만 MERIDIAN_UNIVERSAL=1 로 시도한다.
  local archs=(-target arm64-apple-macosx11.0)
  if [ "${MERIDIAN_UNIVERSAL:-}" = "1" ] && [ -d /Applications/Xcode.app ]; then
    echo "  네이티브 UI 빌드 (universal: arm64 + x86_64)"
    swiftc -O -swift-version 5 -target arm64-apple-macosx11.0 \
      -o /tmp/meridian_arm64 mac/Sources/*.swift
    swiftc -O -swift-version 5 -target x86_64-apple-macosx11.0 \
      -o /tmp/meridian_x86 mac/Sources/*.swift
    lipo -create /tmp/meridian_arm64 /tmp/meridian_x86 -output "$APP/Contents/MacOS/Meridian"
    rm -f /tmp/meridian_arm64 /tmp/meridian_x86
  else
    echo "  네이티브 UI 빌드 (AppKit, arm64)"
    swiftc -O -swift-version 5 "${archs[@]}" \
      -o "$APP/Contents/MacOS/Meridian" mac/Sources/*.swift
  fi
}

if [ "${1:-}" = "--code-only" ] && [ -d "$RES/venv" ]; then
  echo "코드만 갱신"
  rm -rf "$RES/meridian" "$RES/web"
  rsync -a --exclude '__pycache__' --exclude '*.pyc' meridian web "$RES/"
  [ -f icon/meridian.icns ] && cp icon/meridian.icns "$RES/meridian.icns"
  build_ui
  codesign --force --deep --sign - "$APP" || echo "   (코드 서명 경고)"
  echo "완료: $APP"
  exit 0
fi
UV="${UV:-$HOME/.local/bin/uv}"
[ -x "$UV" ] || UV="$(command -v uv)" || { echo "uv 가 필요합니다: https://docs.astral.sh/uv/"; exit 1; }

echo "1/6  기존 번들 정리"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$RES"

echo "2/6  파이썬 런타임 (이식형) 준비"
# 반드시 uv 가 관리하는 '이식형' CPython 을 쓴다. 그냥 --python 3.11 이라고만 하면
# uv 는 시스템에 이미 깔린 3.11 을 먼저 집는데, python.org 설치본이나 깃허브 맥
# 러너의 파이썬은 '프레임워크' 빌드라 실행 파일이 /Library/Frameworks/Python.framework
# 를 절대 경로로 물고 있다. 그걸 번들에 복사하면, 그 프레임워크가 없는 맥에서는
# 엔진이 뜨자마자 죽는다 ("엔진이 시작하자마자 종료됐습니다"). 이식형 빌드는
# 실행 파일 기준 상대 경로로만 라이브러리를 찾아서 어디로 옮겨도 돈다.
"$UV" python install 3.11 >/dev/null
PYBASE="$("$UV" python find --python-preference only-managed 3.11)"
PYROOT="$("$PYBASE" -c 'import os,sys; print(os.path.dirname(os.path.dirname(os.path.realpath(sys.executable))))')"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$PYROOT/" "$RES/python/"
PY="$RES/python/bin/python3.11"

echo "3/6  의존성 설치 (몇 분 걸립니다)"
# 가상환경을 만들지 않고 번들 안 파이썬에 바로 깐다. 가상환경의 pyvenv.cfg 는
# 기준 파이썬을 '빌드한 맥의 절대 경로' 로 적어 두므로, 옮기면 표준 라이브러리를
# 못 찾는다. 바로 깔면 파이썬이 자기 위치에서 전부 찾는다.
rm -f "$RES/python/lib/python3.11/EXTERNALLY-MANAGED"
"$UV" pip install --python "$PY" --break-system-packages -q \
  numpy scipy "opencv-contrib-python-headless>=4.10" rawpy pillow \
  fastapi "uvicorn[standard]" python-multipart exifread
# 화면(Engine.swift)은 venv/bin/python 을 띄운다. 그 자리를 번들 파이썬으로 잇는다.
mkdir -p "$RES/venv/bin"
for f in python python3 python3.11; do
  ln -sf "../../python/bin/python3.11" "$RES/venv/bin/$f"
done

# 번들 파이썬이 정말 혼자 서는지 확인한다. 바깥 경로를 하나라도 물고 있으면
# 빌드한 맥에서는 멀쩡히 돌다가 다른 맥에서만 죽는다 — 그래서 여기서 막는다.
if otool -L "$PY" | grep -qE "/Library/Frameworks/Python|/opt/homebrew|/usr/local|/Users/"; then
  echo "번들 파이썬이 바깥 라이브러리를 물고 있습니다:"; otool -L "$PY"; exit 1
fi
if ! env -i HOME="$HOME" PATH=/usr/bin:/bin "$RES/venv/bin/python" -B -I -c \
     "import numpy, scipy, cv2, rawpy, uvicorn, fastapi" ; then
  echo "번들 파이썬만으로 라이브러리를 불러오지 못했습니다"; exit 1
fi

echo "4/6  앱 코드 복사"
rsync -a --exclude '__pycache__' --exclude '*.pyc' meridian "$RES/"
rsync -a web "$RES/"

echo "5/6  네이티브 UI 빌드와 Info.plist"
build_ui

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Meridian</string>
  <key>CFBundleDisplayName</key><string>Meridian</string>
  <key>CFBundleIdentifier</key><string>com.doozymalen.meridian</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>Meridian</string>
  <key>CFBundleIconFile</key><string>meridian.icns</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticTermination</key><false/>
  <key>NSSupportsSuddenTermination</key><false/>
  <key>NSRequiresAquaSystemAppearance</key><false/>
  <key>NSHumanReadableCopyright</key><string>파노라마 이미지 스티칭</string>
</dict>
</plist>
PLIST

echo "6/6  아이콘과 서명"
if [ -f icon/meridian.icns ]; then cp icon/meridian.icns "$RES/meridian.icns"; fi
# 서명이 없으면 Gatekeeper 가 막는다. 자체 서명(ad-hoc)으로 최소한은 맞춰 둔다.
codesign --force --deep --sign - "$APP" 2>/dev/null || echo "   (코드 서명 건너뜀)"

SIZE=$(du -sh "$APP" | cut -f1)
echo
echo "완료: $APP  ($SIZE)"
echo "실행: open $APP"
