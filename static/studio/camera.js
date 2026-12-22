'use strict';

// The <video> plays continuously. Only this transparent canvas waits for analysis.
function drawLandmarks(ctx, width, height, data) {
  ctx.clearRect(0, 0, width, height);
  if (data.no_pose) return;
  const points = data.points.map(p => p && [p[0] * width, p[1] * height]);
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (const [a, b] of data.connections) {
    if (!points[a] || !points[b]) continue;
    ctx.moveTo(...points[a]);
    ctx.lineTo(...points[b]);
  }
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = '#1467e4';
  ctx.stroke();
  ctx.beginPath();
  for (const p of points) {
    if (!p) continue;
    ctx.moveTo(p[0] + 3, p[1]);
    ctx.arc(p[0], p[1], 3, 0, 2 * Math.PI);
  }
  ctx.fillStyle = '#9bff36';
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = '#23534b';
  ctx.stroke();
}

function trackCamera({video, preview, fps, signal, predict, onResult, onError}) {
  const input = document.createElement('canvas');
  const capture = input.getContext('2d', {alpha:false});
  const overlay = preview.getContext('2d');
  const hasVideoCallback = typeof video.requestVideoFrameCallback === 'function';
  let callback, expiry, lastFrame = -1, busy = false, waiting = false;
  let samples = 0, analyses = 0, start = performance.now();
  let lastResult = -Infinity, lastState = null;

  // Keep one request in flight. A slow response never queues old camera frames.
  async function analyze() {
    if (busy || !waiting || signal.aborted || document.hidden) return;
    busy = true;
    waiting = false;
    const captured = performance.now();
    try {
      // Limit the long edge in either orientation without enlarging small frames.
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.round(video.videoWidth * scale);
      const height = Math.round(video.videoHeight * scale);
      if (width !== input.width || height !== input.height || width !== preview.width || height !== preview.height) {
        input.width = preview.width = width;
        input.height = preview.height = height;
      }
      capture.drawImage(video, 0, 0, width, height);
      const jpeg = await new Promise(resolve => input.toBlob(resolve, 'image/jpeg', 0.75));
      if (signal.aborted) return;
      if (!jpeg) throw new Error('Could not encode the camera frame.');
      const data = await predict(jpeg);
      if (signal.aborted || document.hidden) return;
      const now = performance.now();
      if (now - captured > 650) {
        // Do not display a correction for a position the user already left.
        onResult({no_pose:true, slow:true, message:'Your camera is on. Waiting for a new frame.'});
        return;
      }
      drawLandmarks(overlay, width, height, data);
      analyses++;
      clearTimeout(expiry);
      expiry = setTimeout(() => overlay.clearRect(0, 0, width, height), 450);

      // Redraw the text/chart less often than the moving joints.
      const state = data.no_pose ? 'missing' : data.pose;
      if (state !== lastState || now - lastResult >= 100) {
        lastState = state;
        lastResult = now;
        onResult(data);
      }
    } catch (error) {
      if (!signal.aborted) onError(error);
    } finally {
      busy = false;
      if (waiting && !signal.aborted) analyze();
    }
  }

  function schedule() {
    callback = hasVideoCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  }
  function tick(now, metadata) {
    if (signal.aborted) return;
    schedule();
    if (document.hidden || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
    const frame = metadata?.presentedFrames ?? (video.getVideoPlaybackQuality?.().totalVideoFrames || video.currentTime);
    if (lastFrame === frame) return;
    lastFrame = frame;
    samples++;
    const elapsed = now - start;
    if (elapsed >= 1000) {
      const cameraRate = Math.round(samples * 1000 / elapsed);
      const analysisRate = Math.round(analyses * 1000 / elapsed);
      fps.textContent = cameraRate + ' FPS · Analysis ' + analysisRate + '/s';
      samples = analyses = 0;
      start = now;
    }
    waiting = true;
    analyze();
  }
  signal.addEventListener('abort', () => {
    if (hasVideoCallback) video.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
    clearTimeout(expiry);
    waiting = false;
  }, {once:true});
  schedule();
}
