"""Phone Camera Server for WeldGuard.

Dual-mode server:
1. HTTPS mode (port 5555) — real-time streaming via getUserMedia (needs cert accept)
2. HTTP mode (port 5556) — iOS-friendly video capture via native camera picker
   (uses <input type="file" capture="environment"> which works on plain HTTP)

Usage:
    python -m weldguard.dashboard.phone_camera [--port 5555]
"""
import argparse
import json
import os
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path

from flask import Flask, Response, request, jsonify

# ── Two Flask apps: one HTTPS for streaming, one HTTP for capture upload ──
app_https = Flask(__name__)
app_http = Flask(__name__)

# Shared state
_latest_frame: bytes = b""
_frame_time: float = 0.0
_connected = False
_phone_info: dict = {}
_uploaded_video: bytes = b""
_uploaded_video_time: float = 0.0

# SSL paths
_SSL_DIR = Path(__file__).parent / "ssl"
_CERT_FILE = _SSL_DIR / "cert.pem"
_KEY_FILE = _SSL_DIR / "key.pem"


def _ensure_ssl_certs(force=False):
    _SSL_DIR.mkdir(parents=True, exist_ok=True)
    if not force and _CERT_FILE.exists() and _KEY_FILE.exists():
        return
    # Include SAN with local IP so mobile browsers accept the cert
    ip = get_local_ip()
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(_KEY_FILE), "-out", str(_CERT_FILE),
        "-days", "365", "-nodes",
        "-subj", f"/CN={ip}",
        "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost",
    ], capture_output=True)


# ═══════════════════════════════════════════════════
# HTTPS app — real-time streaming page
# ═══════════════════════════════════════════════════

STREAM_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>WeldGuard Camera (Stream)</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#0a0a0f;color:#eee;font-family:-apple-system,sans-serif;
    display:flex;flex-direction:column;align-items:center;padding:10px;min-height:100vh}
  h2{margin:8px 0;font-size:18px}
  .sub{font-size:11px;color:#666;margin-bottom:10px}
  #status{padding:6px 16px;border-radius:16px;font-size:13px;font-weight:600;margin-bottom:10px}
  .sw{background:#2d2000;color:#f39c12}.sc{background:#002d0a;color:#2ecc71}
  .se{background:#2d0000;color:#e74c3c}.ss{background:#002d0a;color:#2ecc71;animation:p 1.5s infinite}
  @keyframes p{0%,100%{opacity:1}50%{opacity:.6}}
  video{width:100%;max-width:640px;border:2px solid #222;border-radius:10px;background:#000}
  canvas{display:none}
  .ctrl{margin:14px 0;display:flex;gap:10px;flex-wrap:wrap;justify-content:center}
  button{padding:12px 24px;border:none;border-radius:10px;font-size:15px;font-weight:700;cursor:pointer}
  button:active{transform:scale(.95)}
  .bg{background:#2ecc71;color:#111}.br{background:#e74c3c;color:#fff}
  .bb{background:#3498db;color:#fff;font-size:13px}
  .bo{background:#e67e22;color:#fff}
  button:disabled{opacity:.3;pointer-events:none}
  .stats{display:flex;gap:5px;flex-wrap:wrap;justify-content:center;margin-top:6px}
  .badge{padding:4px 10px;border-radius:12px;background:#151520;border:1px solid #2a2a3a;font-size:11px}
  .help{font-size:12px;color:#888;max-width:500px;text-align:center;margin:12px 0;line-height:1.5;
    background:#111118;padding:12px 16px;border-radius:12px;border:1px solid #2a2a3a}
  .help b{color:#f39c12}
  #permBtn{display:none}
</style>
</head>
<body>
<h2>WeldGuard Live Stream</h2>
<div class="sub">HTTPS mode — real-time frames</div>
<div id="status" class="sw">Tap "Allow Camera" to begin</div>

<button class="bo" id="permBtn" onclick="requestCam()">Allow Camera Access</button>

<video id="video" autoplay playsinline muted></video>
<canvas id="canvas"></canvas>
<div class="ctrl">
  <button class="bg" id="startBtn" onclick="go()" disabled>Start Streaming</button>
  <button class="br" id="stopBtn" onclick="stop()" disabled>Stop</button>
  <button class="bb" onclick="flip()">Flip</button>
</div>
<div class="stats">
  <span class="badge" id="fps">FPS: --</span>
  <span class="badge" id="res">--</span>
  <span class="badge" id="cnt">0 frames</span>
</div>
<div class="help" id="helpBox" style="display:none"></div>
<script>
const V=document.getElementById('video'),C=document.getElementById('canvas'),
  X=C.getContext('2d'),S=document.getElementById('status');
let on=false,face='environment',str=null,n=0,lt=Date.now(),fc=0,rdy=false;
function ss(t,c){S.textContent=t;S.className=c}
function showHelp(html){const h=document.getElementById('helpBox');h.innerHTML=html;h.style.display=html?'block':'none'}

// Check if getUserMedia is available (requires secure context)
function checkSecureContext(){
  if(!window.isSecureContext){
    ss('Not a secure context — camera blocked','se');
    showHelp('<b>This page must be served over HTTPS.</b><br>'+
      'Your browser is blocking camera access because the connection is not secure.<br>'+
      'Make sure you\'re using the <b>https://</b> URL.');
    return false;
  }
  if(!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){
    ss('Camera API not available','se');
    showHelp('<b>getUserMedia not supported.</b><br>'+
      'On iOS, make sure you\'re using Safari (not an in-app browser).<br>'+
      'On Android, use Chrome.');
    return false;
  }
  return true;
}

async function requestCam(){
  if(!checkSecureContext()) return;
  document.getElementById('permBtn').style.display='none';
  await cam();
}

async function cam(){
  if(str){str.getTracks().forEach(t=>t.stop());str=null}
  rdy=false;ss('Requesting camera permission...','sw');showHelp('');
  try{
    str=await navigator.mediaDevices.getUserMedia({
      video:{facingMode:{ideal:face},width:{ideal:1280},height:{ideal:720}},audio:false});
    V.srcObject=str;
    await new Promise((r,j)=>{V.onloadedmetadata=()=>V.play().then(r).catch(j);setTimeout(()=>j('timeout'),8000)});
    rdy=true;
    let s=str.getVideoTracks()[0].getSettings();
    document.getElementById('res').textContent=(s.width||V.videoWidth)+'x'+(s.height||V.videoHeight);
    document.getElementById('startBtn').disabled=false;
    ss('Camera ready — tap Start','sc');
    showHelp('');
    fetch('/phone_info',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({w:s.width,h:s.height,face:face,ua:navigator.userAgent})}).catch(()=>{});
  }catch(e){
    let m='Camera error: '+(e.message||e);
    if(e.name==='NotAllowedError'){
      m='Camera permission denied';
      const isIOS=/iPad|iPhone|iPod/.test(navigator.userAgent);
      if(isIOS){
        showHelp('<b>Camera permission denied.</b><br>'+
          'Go to <b>Settings > Safari > Camera</b> and set to <b>Allow</b>.<br>'+
          'Then reload this page.');
      }else{
        showHelp('<b>Camera permission denied.</b><br>'+
          'Tap the lock/info icon in the address bar, then allow Camera.<br>'+
          'Or go to <b>Settings > Site Settings > Camera</b> and allow this site.');
      }
    }else if(e.name==='NotFoundError'){
      m='No camera found';
      showHelp('No camera was detected on this device.');
    }else if(e.name==='NotReadableError'||e.name==='AbortError'){
      m='Camera in use by another app';
      showHelp('Close other apps using the camera, then try again.');
    }else{
      showHelp('<b>Error:</b> '+m+'<br>Make sure you accepted the certificate warning.');
    }
    ss(m,'se');
    document.getElementById('permBtn').style.display='inline-block';
    document.getElementById('permBtn').textContent='Retry Camera Access';
  }
}
function flip(){face=face==='environment'?'user':'environment';cam()}
function go(){
  if(!rdy)return ss('Camera not ready','se');
  on=true;n=0;document.getElementById('startBtn').disabled=true;
  document.getElementById('stopBtn').disabled=false;ss('Streaming...','ss');send();
}
function stop(){
  on=false;document.getElementById('startBtn').disabled=false;
  document.getElementById('stopBtn').disabled=true;ss('Stopped — '+n+' frames','sw');
}
async function send(){
  if(!on)return;
  if(V.readyState>=2&&V.videoWidth>0){
    let s=Math.min(1,640/V.videoWidth);
    C.width=Math.round(V.videoWidth*s);C.height=Math.round(V.videoHeight*s);
    X.drawImage(V,0,0,C.width,C.height);
    try{
      let b=await new Promise(r=>C.toBlob(r,'image/jpeg',0.70));
      if(b&&on){await fetch('/frame',{method:'POST',body:b});n++;fc++;
        document.getElementById('cnt').textContent=n+' frames';
        let now=Date.now();if(now-lt>=1000){document.getElementById('fps').textContent='FPS: '+fc;fc=0;lt=now}}
    }catch(e){ss('Connection lost...','se');if(on)setTimeout(send,500);return}
  }
  if(on)setTimeout(send,66);
}

// On page load: check context and show appropriate UI
(function init(){
  if(location.protocol!=='https:'&&location.hostname!=='localhost'){
    ss('Redirecting to HTTPS...','se');
    setTimeout(()=>{location.href=location.href.replace('http:','https:')},500);
    return;
  }
  if(!checkSecureContext()) return;
  // Show the permission button — user must tap to trigger permission dialog
  // (mobile browsers require user gesture for getUserMedia)
  document.getElementById('permBtn').style.display='inline-block';
  ss('Tap "Allow Camera Access" to start','sw');
})();
</script>
</body></html>"""


# ═══════════════════════════════════════════════════
# HTTP app — iOS-friendly capture page (no HTTPS needed)
# ═══════════════════════════════════════════════════

CAPTURE_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>WeldGuard Camera</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#0a0a0f;color:#eee;font-family:-apple-system,sans-serif;
    display:flex;flex-direction:column;align-items:center;padding:16px;min-height:100vh}
  h2{margin:12px 0 4px;font-size:22px}
  .sub{font-size:13px;color:#888;margin-bottom:16px;text-align:center}
  .card{background:#111118;border:1px solid #2a2a3a;border-radius:16px;padding:20px;
    width:100%;max-width:500px;margin-bottom:16px;text-align:center}
  .card h3{font-size:16px;margin-bottom:12px}
  .card p{font-size:13px;color:#999;margin-bottom:14px}
  label.btn,button.btn{
    display:inline-block;padding:16px 32px;border:none;border-radius:14px;
    font-size:17px;font-weight:700;cursor:pointer;text-align:center;
    -webkit-tap-highlight-color:transparent;transition:transform .1s;
  }
  label.btn:active,button.btn:active{transform:scale(.95)}
  .btn-green{background:#2ecc71;color:#111}
  .btn-blue{background:#3498db;color:#fff}
  .btn-orange{background:#e67e22;color:#fff}
  input[type=file]{display:none}
  #status{padding:10px 20px;border-radius:16px;font-size:14px;font-weight:600;
    margin:12px 0;text-align:center;max-width:500px;width:100%}
  .sw{background:#2d2000;color:#f39c12}
  .sc{background:#002d0a;color:#2ecc71}
  .se{background:#2d0000;color:#e74c3c}
  .su{background:#001a2d;color:#3498db}
  #preview{width:100%;max-width:500px;border-radius:12px;margin:10px 0;display:none}
  .progress{width:100%;max-width:500px;height:6px;background:#222;border-radius:3px;margin:8px 0;overflow:hidden}
  .progress-bar{height:100%;background:#2ecc71;border-radius:3px;transition:width .3s}
  .modes{display:flex;gap:10px;margin-bottom:16px;flex-wrap:wrap;justify-content:center}
  .mode-btn{padding:10px 20px;border:2px solid #333;border-radius:12px;background:#111;
    color:#aaa;font-size:14px;font-weight:600;cursor:pointer}
  .mode-btn.active{border-color:#2ecc71;color:#2ecc71;background:#0a1a0f}
</style>
</head>
<body>

<h2>WeldGuard Camera</h2>
<div class="sub">Point your phone camera at the weld</div>

<div class="modes">
  <div class="mode-btn active" id="modeVideo" onclick="setMode('video')">Record Video</div>
  <div class="mode-btn" id="modePhoto" onclick="setMode('photo')">Take Photo</div>
  <div class="mode-btn" id="modeContinuous" onclick="setMode('continuous')">Live Stream</div>
</div>

<div id="status" class="sw">Choose a mode above and capture</div>

<!-- VIDEO CAPTURE -->
<div class="card" id="videoCard">
  <h3>Record a Video Clip</h3>
  <p>Opens your phone's camera app. Record the weld, then tap Done.<br>
     The video is uploaded to WeldGuard for analysis.</p>
  <label class="btn btn-green" for="videoInput">Open Camera</label>
  <input type="file" id="videoInput" accept="video/*" capture="environment">
</div>

<!-- PHOTO CAPTURE -->
<div class="card" id="photoCard" style="display:none">
  <h3>Take a Photo</h3>
  <p>Snap a single frame of the weld for quick analysis.</p>
  <label class="btn btn-blue" for="photoInput">Take Photo</label>
  <input type="file" id="photoInput" accept="image/*" capture="environment">
</div>

<!-- CONTINUOUS STREAM (frames from video element) -->
<div class="card" id="continuousCard" style="display:none">
  <h3>Live Stream</h3>
  <p>Streams frames in real-time via HTTPS.<br>
     You'll be redirected to the secure page and asked to accept the certificate.</p>
  <button class="btn btn-orange" onclick="startLive()">Start Live Stream</button>
  <button class="btn btn-blue" onclick="stopLive()" id="stopLive" style="display:none;margin-top:10px">Stop</button>
</div>

<div class="progress" id="progressWrap" style="display:none">
  <div class="progress-bar" id="progressBar" style="width:0%"></div>
</div>
<video id="preview" controls playsinline></video>

<script>
let mode = 'video';

function setMode(m) {
  mode = m;
  document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('mode' + m.charAt(0).toUpperCase() + m.slice(1)).classList.add('active');
  document.getElementById('videoCard').style.display = m === 'video' ? 'block' : 'none';
  document.getElementById('photoCard').style.display = m === 'photo' ? 'block' : 'none';
  document.getElementById('continuousCard').style.display = m === 'continuous' ? 'block' : 'none';
}

function setStatus(text, cls) {
  const s = document.getElementById('status');
  s.textContent = text;
  s.className = cls;
}

// ── VIDEO UPLOAD ──
document.getElementById('videoInput').addEventListener('change', async function(e) {
  const file = e.target.files[0];
  if (!file) return;

  setStatus('Uploading video (' + (file.size / 1024 / 1024).toFixed(1) + ' MB)...', 'su');
  document.getElementById('progressWrap').style.display = 'block';

  const preview = document.getElementById('preview');
  preview.src = URL.createObjectURL(file);
  preview.style.display = 'block';

  // Upload via XMLHttpRequest for progress
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/upload_video');
  xhr.upload.onprogress = function(e) {
    if (e.lengthComputable) {
      const pct = Math.round(e.loaded / e.total * 100);
      document.getElementById('progressBar').style.width = pct + '%';
      setStatus('Uploading... ' + pct + '%', 'su');
    }
  };
  xhr.onload = function() {
    if (xhr.status === 200) {
      setStatus('Video uploaded! Go back to WeldGuard dashboard to see results.', 'sc');
    } else {
      setStatus('Upload failed: ' + xhr.statusText, 'se');
    }
    document.getElementById('progressWrap').style.display = 'none';
  };
  xhr.onerror = function() {
    setStatus('Upload failed — check connection', 'se');
    document.getElementById('progressWrap').style.display = 'none';
  };
  xhr.send(file);
});

// ── PHOTO UPLOAD ──
document.getElementById('photoInput').addEventListener('change', async function(e) {
  const file = e.target.files[0];
  if (!file) return;
  setStatus('Uploading photo...', 'su');
  try {
    await fetch('/upload_photo', { method: 'POST', body: file });
    setStatus('Photo uploaded! Check WeldGuard dashboard.', 'sc');
  } catch(e) {
    setStatus('Upload failed: ' + e.message, 'se');
  }
});

// ── CONTINUOUS STREAM — requires HTTPS, redirect if on HTTP ──
let liveOn = false;
let liveStream = null;

function startLive() {
  // getUserMedia requires HTTPS — redirect to HTTPS streaming page
  if (!window.isSecureContext) {
    const httpsPort = location.port ? (parseInt(location.port) - 1) : 5555;
    const httpsUrl = 'https://' + location.hostname + ':' + httpsPort;
    setStatus('Live Stream requires HTTPS. Redirecting...', 'su');
    setTimeout(() => { window.location.href = httpsUrl; }, 1000);
    return;
  }
  // If somehow on HTTPS, try getUserMedia
  startLiveActual();
}

async function startLiveActual() {
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 640 } }, audio: false
    });
    const video = document.createElement('video');
    video.srcObject = liveStream;
    video.setAttribute('playsinline', '');
    await video.play();

    liveOn = true;
    document.getElementById('stopLive').style.display = 'inline-block';
    setStatus('Live streaming...', 'sc');

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    let n = 0;

    async function sendFrame() {
      if (!liveOn) return;
      if (video.readyState >= 2) {
        canvas.width = Math.min(640, video.videoWidth);
        canvas.height = Math.round(canvas.width * video.videoHeight / video.videoWidth);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        try {
          const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.7));
          if (blob) { await fetch('/frame', { method: 'POST', body: blob }); n++; }
          setStatus('Streaming... ' + n + ' frames', 'sc');
        } catch(e) {}
      }
      if (liveOn) setTimeout(sendFrame, 80);
    }
    sendFrame();
  } catch(e) {
    setStatus('Camera denied — use Video or Photo mode instead. Error: ' + (e.message || e), 'se');
  }
}

function stopLive() {
  liveOn = false;
  if (liveStream) { liveStream.getTracks().forEach(t => t.stop()); liveStream = null; }
  document.getElementById('stopLive').style.display = 'none';
  setStatus('Stopped', 'sw');
}
</script>
</body></html>"""


# ── HTTPS routes (real-time streaming) ──
@app_https.route("/")
def https_index():
    return STREAM_HTML

@app_https.route("/frame", methods=["POST"])
def https_frame():
    global _latest_frame, _frame_time, _connected
    _latest_frame = request.data
    _frame_time = time.time()
    _connected = True
    return "ok", 200

@app_https.route("/phone_info", methods=["POST"])
def https_phone_info():
    global _phone_info
    _phone_info = request.json or {}
    return "ok", 200

@app_https.route("/latest_frame")
def https_latest_frame():
    if _latest_frame:
        return Response(_latest_frame, mimetype="image/jpeg")
    return Response(b"", status=204)

@app_https.route("/status")
def https_status():
    age = time.time() - _frame_time if _frame_time > 0 else 999
    return json.dumps({"connected": _connected and age < 3.0, "frame_age": round(age, 2)})


# ── HTTP routes (iOS-friendly capture + upload) ──
@app_http.route("/")
def http_index():
    return CAPTURE_HTML

@app_http.route("/frame", methods=["POST"])
def http_frame():
    global _latest_frame, _frame_time, _connected
    _latest_frame = request.data
    _frame_time = time.time()
    _connected = True
    return "ok", 200

@app_http.route("/upload_video", methods=["POST"])
def http_upload_video():
    global _uploaded_video, _uploaded_video_time
    _uploaded_video = request.data
    _uploaded_video_time = time.time()
    return "ok", 200

@app_http.route("/upload_photo", methods=["POST"])
def http_upload_photo():
    global _latest_frame, _frame_time, _connected
    _latest_frame = request.data
    _frame_time = time.time()
    _connected = True
    return "ok", 200

@app_http.route("/latest_frame")
def http_latest_frame():
    if _latest_frame:
        return Response(_latest_frame, mimetype="image/jpeg")
    return Response(b"", status=204)

@app_http.route("/status")
def http_status():
    age = time.time() - _frame_time if _frame_time > 0 else 999
    has_video = len(_uploaded_video) > 0 and (time.time() - _uploaded_video_time) < 300
    return json.dumps({
        "connected": _connected and age < 3.0,
        "frame_age": round(age, 2),
        "has_uploaded_video": has_video,
        "uploaded_video_size": len(_uploaded_video),
    })

@app_http.route("/get_uploaded_video")
def http_get_uploaded_video():
    if _uploaded_video:
        return Response(_uploaded_video, mimetype="video/mp4")
    return Response(b"", status=204)


# ── Shared helpers ──

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def get_frame():
    return _latest_frame if _latest_frame else None

def get_frame_age():
    if _frame_time == 0:
        return 999.0
    return time.time() - _frame_time

def is_connected():
    return _connected and get_frame_age() < 3.0

def get_uploaded_video():
    """Get the uploaded video bytes (from iOS capture mode)."""
    if _uploaded_video and (time.time() - _uploaded_video_time) < 300:
        return _uploaded_video
    return None

def clear_uploaded_video():
    global _uploaded_video, _uploaded_video_time
    _uploaded_video = b""
    _uploaded_video_time = 0.0


_https_thread = None
_http_thread = None
_https_port = None
_http_port = None
_https_ok = False
_http_ok = False


def _check_port(port, use_ssl=False, timeout=2.0):
    """Check if a server is responding on the given port."""
    import urllib.request
    scheme = "https" if use_ssl else "http"
    try:
        ctx = None
        if use_ssl:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(f"{scheme}://127.0.0.1:{port}/status")
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
        return resp.status == 200
    except Exception:
        return False


def start_server(port=5555):
    """Start both HTTPS (port) and HTTP (port+1) servers. Returns dict with URLs."""
    global _https_thread, _http_thread, _https_port, _http_port, _https_ok, _http_ok

    ip = get_local_ip()
    _https_port = port
    _http_port = port + 1

    # Regenerate certs each time to include current IP in SAN
    _ensure_ssl_certs(force=True)

    # Start HTTPS server (for real-time streaming on desktop/Android)
    if _https_thread is None or not _https_thread.is_alive():
        _https_ok = False

        # Build SSLContext using stdlib ssl (no pyopenssl dependency)
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(str(_CERT_FILE), str(_KEY_FILE))

        def run_https():
            global _https_ok
            try:
                _https_ok = True
                app_https.run(host="0.0.0.0", port=port, threaded=True,
                              use_reloader=False,
                              ssl_context=ssl_ctx)
            except Exception as e:
                _https_ok = False
                import traceback
                print(f"[WeldGuard] HTTPS server error on port {port}: {e}")
                traceback.print_exc()
        _https_thread = threading.Thread(target=run_https, daemon=True)
        _https_thread.start()

    # Start HTTP server (for iOS capture mode — no HTTPS needed)
    if _http_thread is None or not _http_thread.is_alive():
        _http_ok = False

        def run_http():
            global _http_ok
            try:
                _http_ok = True
                app_http.run(host="0.0.0.0", port=port + 1, threaded=True,
                             use_reloader=False)
            except Exception as e:
                _http_ok = False
                import traceback
                print(f"[WeldGuard] HTTP server error on port {port + 1}: {e}")
                traceback.print_exc()
        _http_thread = threading.Thread(target=run_http, daemon=True)
        _http_thread.start()

    time.sleep(1.5)  # Give servers a moment to bind

    # Verify both servers are responding
    https_live = _https_thread.is_alive() if _https_thread else False
    http_live = _http_thread.is_alive() if _http_thread else False

    if not https_live:
        print(f"[WeldGuard] WARNING: HTTPS server on port {port} failed to start!")
    else:
        # Quick health check
        if _check_port(port, use_ssl=True):
            print(f"[WeldGuard] HTTPS server OK on port {port}")
        else:
            print(f"[WeldGuard] WARNING: HTTPS server on port {port} — thread alive but not responding")

    if not http_live:
        print(f"[WeldGuard] WARNING: HTTP server on port {port + 1} failed to start!")
    else:
        print(f"[WeldGuard] HTTP server OK on port {port + 1}")

    return {
        "https_url": f"https://{ip}:{port}",
        "http_url": f"http://{ip}:{port + 1}",
        "ip": ip,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WeldGuard Phone Camera Server")
    parser.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()

    ip = get_local_ip()
    print(f"\n{'='*60}")
    print(f"  WeldGuard Phone Camera Server")
    print(f"{'='*60}")
    print(f"\n  For iPhone / iOS (recommended):")
    print(f"    http://{ip}:{args.port + 1}")
    print(f"    Uses native camera app — no permissions needed!")
    print(f"\n  For Android / Desktop (real-time streaming):")
    print(f"    https://{ip}:{args.port}")
    print(f"    Accept the certificate warning, then stream live.")
    print(f"\n  Both devices must be on the same WiFi network.")
    print(f"{'='*60}\n")

    urls = start_server(args.port)

    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
