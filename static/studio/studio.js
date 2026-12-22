'use strict';

const $ = id => document.getElementById(id);
const poses = [
  ['Vrukshasana', 'Tree pose', 'Standing balance', '#ced4b4'],
  ['Triangle', 'Triangle pose', 'Standing side bend', '#facdb5'],
  ['Natarajasana', 'Dancer pose', 'Standing backbend', '#dfcee1'],
  ['BaddhaKonasana', 'Butterfly pose', 'Seated hip opener', '#cadded'],
  ['Veerabhadrasana', 'Warrior pose', 'Standing lunge', '#f2dca8'],
  ['Downward_dog', 'Downward-facing dog', 'Inversion', '#cadeeb'],
  ['UtkataKonasana', 'Goddess pose', 'Wide squat', '#f5cfd1'],
  ['ArdhaChandrasana', 'Half Moon pose', 'One-leg balance', '#d5e3d5']
].map(([id, name, category, tint], index) => ({ id, name, category, tint, index }));
const poseById = id => poses.find(p => p.id === id);
const percent = new Intl.NumberFormat('en-US', {style:'percent', maximumFractionDigits:2});
const degrees = n => n.toLocaleString('en-US', {maximumFractionDigits:1}) + '°';
let page = 'studio';
let currentSample = null;
let pending = null;
let stream = null;
let lastPose = null;
let holdTime = 0;
let liveSession = false;
let noticeTimeout;

function notice(text) {
  clearTimeout(noticeTimeout);
  $('notice').textContent = text;
  $('notice').hidden = false;
  noticeTimeout = setTimeout(() => { $('notice').hidden = true; }, 2700);
}
function preference(key, initial) {
  try { return JSON.parse(localStorage.getItem('yoga.' + key)) ?? initial; }
  catch { return initial; }
}
function save(key, value) {
  try { localStorage.setItem('yoga.' + key, JSON.stringify(value)); }
  catch { notice('Your browser can only save this preference for this session.'); }
}
const saved = preference('favorites', []);
const favorites = new Set(Array.isArray(saved) ? saved : []);
let voice = Boolean(preference('voice', true));
const supportsVoice = 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;
function showVoice() {
  $('voice').setAttribute('aria-checked', String(voice && supportsVoice));
  $('voice').querySelector('use').setAttribute('href', voice && supportsVoice ? '#sound' : '#mute');
  $('voice').title = supportsVoice ? 'Voice coach ' + (voice ? 'on' : 'off') : 'The voice coach is unavailable in this browser.';
}
function markSpeech(text) {
  $('replay').disabled = Boolean(text);
  for (const row of $('guidance').children) row.classList.toggle('speaking', row.textContent === text);
}
const coach = new VoiceCoach(window.speechSynthesis, window.SpeechSynthesisUtterance,
  markSpeech, reason => {
    if (reason === 'not-allowed' && !$('metrics').hidden) {
      notice('Select “Replay” to listen to the cues.');
    } else if (reason === 'language-unavailable' || reason === 'voice-unavailable') {
      notice('Enable an English voice on your device, then select Replay.');
    } else {
      notice('Audio could not start. Turn the voice coach off and on to retry.');
    }
  });
function syncVoice() {
  showVoice();
  $('replay').hidden = !voice || !supportsVoice;
  coach.enable(voice && supportsVoice);
}
$('voice').onclick = () => {
  if (!supportsVoice) return notice($('voice').title);
  voice = !voice;
  save('voice', voice);
  syncVoice();
  if (voice && !coach.items.length) coach.update("enabled", "", ["Voice coach on."]);
};
$('replay').onclick = () => coach.replay();
syncVoice();

function showCards() {
  const list = page === 'favorites' ? poses.filter(p => favorites.has(p.id)) :
    page === 'studio' ? poses.slice(0, 4) : poses;
  $('cards').replaceChildren();
  $('empty').hidden = list.length > 0;
  $('list-description').hidden = !list.length || page === 'studio';
  for (const pose of list) {
    const card = $('card').content.firstElementChild.cloneNode(true);
    const link = card.querySelector('a');
    const button = card.querySelector('button');
    link.href = '#sample/' + pose.id;
    link.querySelector('h3').textContent = pose.name;
    link.querySelector('span').textContent = pose.category;
    link.setAttribute('aria-label', 'Analyze ' + pose.name);
    card.style.setProperty('--tint', pose.tint);
    card.style.setProperty('--x', (0.05 + (pose.index % 4) * 33.3) + '%');
    card.style.setProperty('--y', pose.index < 4 ? '.3%' : '99.7%');
    function sync() {
      const active = favorites.has(pose.id);
      button.setAttribute('aria-pressed', active);
      button.title = pose.name + (active ? ' · Remove from favorites' : ' · Add to favorites');
      button.setAttribute('aria-label', button.title);
    }
    button.onclick = () => {
      if (favorites.has(pose.id)) favorites.delete(pose.id);
      else favorites.add(pose.id);
      save('favorites', [...favorites]);
      if (page === 'favorites') showCards();
      else sync();
    };
    sync();
    $('cards').append(card);
  }
}

function stop(interrupt = false) {
  pending?.abort();
  pending = null;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  $('camera').hidden = true;
  $('camera').srcObject = null;
  $('output').removeAttribute('src');
  const preview = $('preview');
  preview.getContext('2d').clearRect(0, 0, preview.width, preview.height);
  coach.reset(interrupt);
  liveSession = false;
  lastPose = null;
}
function navigate() {
  // Keep bookmarks from earlier releases working.
  const original = location.hash.slice(1);
  const routes = {studyo:'studio', pozlar:'poses', favoriler:'favorites'};
  const hash = Object.hasOwn(routes, original) ? routes[original] : original.replace(/^ornek\//, 'sample/');
  if (hash !== original) history.replaceState(null, '', '#' + hash);
  const example = hash.startsWith('sample/') && poseById(hash.slice('sample/'.length));
  if (example) return loadSample(example);
  stop(true);
  page = ['poses', 'favorites'].includes(hash) ? hash : 'studio';
  document.querySelectorAll('nav a').forEach(a => {
    if (a.hash === '#' + page) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  $('analysis').hidden = true;
  $('home').hidden = $('all').hidden = page !== 'studio';
  $('library').hidden = false;
  $('list-title').textContent = {studio:'Sample poses', poses:'Pose library', favorites:'Favorites'}[page];
  $('list-description').textContent = page === 'favorites' ?
    'Select a saved pose to see its analysis.' :
    'Select a pose to view the results for its sample photo.';
  showCards();
  window.scrollTo(0, 0);
}
function back() {
  if (location.hash.startsWith('#sample/')) location.hash = page;
  else navigate();
}
window.addEventListener('hashchange', navigate);
window.addEventListener('pagehide', () => stop(true));
window.addEventListener('pageshow', e => { if (e.persisted) navigate(); });
document.querySelectorAll('header a').forEach(a => {
  a.onclick = () => { if (a.hash === location.hash) navigate(); };
});
$('back').onclick = $('stop-camera').onclick = back;
$('guide').onclick = $('how').onclick = () => $('help-dialog').showModal();
$('reference').onclick = () => $('ref-dialog').showModal();
document.querySelectorAll('dialog').forEach(dialog => {
  dialog.onclick = event => {
    const rect = dialog.getBoundingClientRect();
    if (event.target === dialog &&
        (event.clientX < rect.left || event.clientX > rect.right ||
         event.clientY < rect.top || event.clientY > rect.bottom)) dialog.close();
  };
});

function begin(type, label) {
  stop();
  liveSession = type === 'camera';
  pending = new AbortController();
  for (const id of ['home','library','output','preview','live','metrics','message','chart','reference']) $(id).hidden = true;
  $('analysis').hidden = $('loading').hidden = false;
  $('loading').querySelector('span').textContent = type === 'camera' ? 'Waiting for camera permission…' : 'Analyzing image…';
  $('source').textContent = label;
  $('replace').hidden = type !== 'photo';
  $('next').hidden = type !== 'sample';
  $('timer').hidden = type !== 'camera';
  $('differences').open = false;
  $('output').removeAttribute('src');
  $('output').alt = 'Pose with joint landmarks';
  window.scrollTo(0, 0);
  return pending.signal;
}
function message(title, detail, retry, silent = false) {
  $('loading').hidden = $('metrics').hidden = $('chart').hidden = $('reference').hidden = true;
  $('message').hidden = false;
  if (!silent && (liveSession || title === 'Pose not detected')) {
    coach.update('missing', '', [liveSession ? 'Adjust the camera so your whole body is visible.' : 'Try a photo that shows your whole body.'], liveSession);
  } else {
    coach.reset();
  }
  $('message-title').textContent = title;
  $('message-detail').textContent = detail;
  $('retry').hidden = !retry;
  $('retry').onclick = retry || null;
  lastPose = null;
}
async function request(url, options, signal) {
  const response = await fetch(url, {...options, signal});
  if (!response.ok) throw new Error('The analysis request failed.');
  return response.json();
}
async function stillImage(url, options, label, file) {
  const signal = begin(file ? 'photo' : 'sample', label);
  const retry = file ? chooseFile : () => loadSample(currentSample);
  try {
    const data = await request(url, options, signal);
    if (signal.aborted) return;
    if (data.no_pose) {
      if (file) {
        const url = URL.createObjectURL(file);
        $('output').alt = 'Uploaded photo';
        $('output').src = url;
        $('output').hidden = false;
        signal.addEventListener('abort', () => URL.revokeObjectURL(url), {once:true});
      }
      return message('Pose not detected', data.message, retry);
    }
    $('output').src = 'data:image/jpeg;base64,' + data.annotated_image;
    $('output').hidden = true;
    await $('output').decode();
    if (signal.aborted) return;
    $('output').hidden = false;
    result(data);
  } catch {
    if (!signal.aborted) message('Couldn’t analyze this image', 'Check the photo and your connection to the server, then try again.', retry);
  }
}
function loadSample(pose) {
  currentSample = pose;
  $('next').href = '#sample/' + poses[(pose.index + 1) % poses.length].id;
  stillImage('/api/sample/' + pose.id, {}, 'Sample photo · ' + pose.name);
}

function chooseFile() {
  $('file-error').hidden = true;
  $('upload-dialog').showModal();
}
function upload(file) {
  if (!file) return;
  if (!['image/png','image/jpeg','image/webp'].includes(file.type) || file.size > 15 * 1024 * 1024) {
    $('file-error').hidden = false;
    $('file-error').textContent = 'Choose a JPG, PNG or WebP file no larger than 15 MB.';
    return;
  }
  $('upload-dialog').close();
  const body = new FormData();
  body.append('image', file);
  stillImage('/api/predict_upload', {method:'POST', body}, 'Uploaded photo', file);
}
$('choose').onclick = $('replace').onclick = chooseFile;
$('drop').onclick = () => $('file').click();
$('file').onchange = e => { upload(e.target.files[0]); e.target.value = ''; };
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => {
  e.preventDefault();
  $('drop').classList.remove('over');
  upload(e.dataTransfer.files[0]);
};

async function startCamera() {
  const signal = begin('camera', 'Live camera');
  const video = $('camera');
  try {
    const media = await navigator.mediaDevices.getUserMedia({ video:{width:{ideal:640}, height:{ideal:480}, frameRate:{ideal:30}}, audio:false });
    if (signal.aborted) return media.getTracks().forEach(t => t.stop());
    stream = media;
    video.srcObject = media;
    await video.play();
    if (signal.aborted) return;
    media.getVideoTracks()[0].onended = () => {
      if (signal.aborted) return;
      stop();
      $('live').hidden = $('preview').hidden = true;
      message('Camera disconnected', 'The video stream has stopped.', startCamera);
    };
  } catch {
    if (signal.aborted) return;
    stop();
    return message('Couldn’t open the camera', 'Allow camera access in your browser or return to the studio to upload a photo.', startCamera);
  }
  $('loading').hidden = true;
  video.hidden = $('live').hidden = $('preview').hidden = false;
  $('fps').textContent = 'Live';
  trackCamera({
    video, preview:$('preview'), fps:$('fps'), signal,
    predict: body => request('/api/predict_frame', {method:'POST', body}, signal),
    onResult(data) {
      if (data.slow) message('Analysis delayed', data.message, null, true);
      else if (data.no_pose) message('Waiting for a pose', data.message);
      else result(data);
    },
    onError() {
      stop();
      $('live').hidden = $('preview').hidden = true;
      message('Analysis stopped', 'Check your connection to the server and try again.', startCamera);
    }
  });
}
$('start').onclick = startCamera;

function result(data) {
  const pose = poseById(data.pose);
  const confident = data.confidence >= .65;
  const feedback = data.feedback || [];
  $('message').hidden = $('loading').hidden = true;
  $('metrics').hidden = false;
  $('name').textContent = data.pose_name || pose?.name || 'Unknown pose';
  $('category').textContent = pose?.category || '';
  $('confidence').textContent = percent.format(data.confidence);
  $('alignment').textContent = confident ? Math.max(50, 100 - 11 * feedback.length) + '%' : '—';
  if (!confident) lastPose = null;
  else if (lastPose !== data.pose) {
    lastPose = data.pose;
    holdTime = Date.now();
  }
  $('time').textContent = (lastPose ? Math.floor((Date.now() - holdTime) / 1000) : 0) + ' s';
  if ($('ref-img').getAttribute('src') !== data.ideal_image_url) {
    $('ref-img').src = data.ideal_image_url;
    $('ref-img').alt = 'Reference · ' + $('name').textContent;
    $('ref-title').textContent = $('name').textContent;
  }
  $('reference').hidden = false;
  const cues = data.coach || ['Compare your pose with the reference photo.'];
  const context = !confident ? 'uncertain' : (feedback.length ? data.pose : 'aligned');
  const label = confident ? $('name').textContent : '';
  const guidance = $('guidance');
  if (cues.length !== guidance.children.length ||
      cues.some((text, i) => guidance.children[i].textContent !== text)) {
    guidance.replaceChildren(...cues.map(text => {
      const row = document.createElement('li');
      row.textContent = text;
      return row;
    }));
    markSpeech(coach.active?.text);
  }
  coach.update(context, label, cues, liveSession);
  $('differences').hidden = !confident || !feedback.length;
  $('difference-count').textContent = 'Angle differences (' + feedback.length + ')';
  $('tips').replaceChildren(...feedback.map(item => {
    const row = document.createElement('li');
    const value = document.createElement('b');
    value.textContent = degrees(Math.abs(item.diff));
    row.append(item.joint, value);
    return row;
  }));
  plot(data.chart_data);
}
function plot({labels, current, ideal}) {
  const rows = $('angle-rows');
  if (rows.children.length !== labels.length) {
    rows.replaceChildren(...labels.map(() => {
      const row = document.createElement('div');
      row.className = 'angle';
      row.innerHTML = '<span></span><div aria-hidden="true"><i></i><i></i></div><small></small>';
      return row;
    }));
  }
  const limit = Math.max(180, ...current, ...ideal);
  labels.forEach((label, i) => {
    const row = rows.children[i];
    row.firstElementChild.textContent = label;
    const bars = row.querySelectorAll('i');
    bars[0].style.width = current[i] / limit * 100 + '%';
    bars[1].style.width = ideal[i] / limit * 100 + '%';
    row.lastElementChild.replaceChildren(degrees(current[i]), document.createElement('br'), degrees(ideal[i]));
    row.setAttribute('aria-label', label + ', measured ' + degrees(current[i]) + ', reference ' + degrees(ideal[i]));
  });
  $('chart').hidden = false;
}
navigate();
