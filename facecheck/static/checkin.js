"use strict";
const app = $('app'), video = $('video'), still = $('still'), shoot = $('shoot'), hands = $('handsfree');
const needsTurn = app.dataset.turn === '1';
let token = null, countdown = null, autoReset = null, armed = true, seen = 0;

const camera = Camera(video, $('cams'), () => {
  shoot.disabled = false;
  $('camstatus').textContent = 'Face the camera in good light, then press the button.';
  if (app.dataset.state === 'starting') app.dataset.state = 'ready';
}, e => {
  $('camstatus').textContent = 'Camera not available (' + e.name + '). Allow camera access, close other camera apps'
    + (needsTurn ? ', or ask the professor for manual check-in.' : ', or upload a photo.');
  $('fallback').open = true;
});

// ---------- screens ----------
function show(panel, state) {
  for (const id of ['ready', 'ask', 'result']) $(id).hidden = id !== panel;
  app.dataset.state = state;
  clearInterval(countdown); clearTimeout(autoReset);
}

function reset() {
  token = null; still.hidden = true; $('prompt').hidden = true; $('meter').hidden = true; $('photo').value = '';
  show('ready', camera.ready ? 'ready' : 'starting');
  shoot.disabled = !camera.ready;
  if (camera.ready) $('camstatus').textContent = 'Face the camera in good light, then press the button.';
}

function meter(score) {
  $('meter').hidden = score === null || score === undefined;
  if ($('meter').hidden) return;
  const review = +app.dataset.review, accept = +app.dataset.accept, low = Math.min(0.8, review - 0.05);
  const pct = v => Math.max(0, Math.min(100, (v - low) / (1 - low) * 100));
  $('track').style.setProperty('--review', pct(review) + '%');
  $('track').style.setProperty('--accept', pct(accept) + '%');
  $('needle').style.left = pct(score) + '%';
  $('score').textContent = score.toFixed(3);
}

const TITLES = {recorded: "You're checked in", already: 'Already checked in', review: 'Waiting for the professor',
                rejected: 'Not checked in', error: 'Something went wrong'};
const BADGES = {recorded: '✓', already: '✓', review: '?', rejected: '✕', error: '!'};

function render(r) {
  meter(r.score);
  if (r.status === 'confirm') {
    token = r.token;
    $('askname').textContent = r.name;
    $('askcode').textContent = r.name === r.person ? 'Student code' : r.person;
    $('savenote').hidden = !r.will_save;
    show('ask', 'confirm');
    let left = 60;
    const tick = () => {
      $('ttl').textContent = left + ' s left.';
      if (left-- <= 0) render({status: 'error', message: 'That confirmation expired. Please check in again.'});
    };
    tick(); countdown = setInterval(tick, 1000);
    $('yes').focus();
    return;
  }
  const title = r.code === 'identity_denied' ? 'Sorry about that' : TITLES[r.status];
  $('title').textContent = title || TITLES.error;
  $('badge').textContent = BADGES[r.status] || '!';
  $('who').textContent = r.name || '';
  $('message').textContent = r.message + (r.saved ? ' Photo saved to improve recognition.' : '');
  show('result', r.status);
  $('again').focus();
  if (hands.checked) autoReset = setTimeout(reset, 6000);
}

async function send(url, options) {
  try {
    const response = await fetch(url, options);
    if (!response.ok) throw new Error('server ' + response.status);
    render(await response.json());
  } catch (e) {
    render({status: 'error', message: 'Could not reach the app (' + e.message + ').'});
  }
}

function checkIn(blob, filename, extra = {}) {
  show('ready', 'checking'); shoot.disabled = true; $('camstatus').textContent = 'Checking …';
  const data = new FormData();
  data.append('photo', blob, filename);
  for (const [key, value] of Object.entries(extra)) data.append(key, value);
  send(app.dataset.url, {method: 'POST', body: data});
}

const pause = ms => new Promise(done => setTimeout(done, ms));

async function capture() {
  if (!camera.ready || shoot.disabled) return;
  shoot.disabled = true; armed = false;
  try {
    if (!needsTurn) {
      const photo = camera.grab(still); still.hidden = false;
      checkIn(await photo, 'camera.jpg');
      return;
    }
    show('ready', 'turning');
    const c = await (await fetch(app.dataset.url + '/challenge', {method: 'POST'})).json();
    $('camstatus').textContent = $('prompt').textContent = 'Look straight at the camera';
    $('prompt').hidden = false;
    await pause(1200);
    const front = await camera.grab();
    const ask = c.direction === 'left' ? '← Turn your head LEFT ' : 'Turn your head RIGHT → ';
    for (let n = 3; n > 0; n--) {
      $('camstatus').textContent = $('prompt').textContent = ask + n;
      await pause(900);
    }
    const turned = await camera.grab();
    $('prompt').hidden = true;
    checkIn(front, 'camera.jpg', {turn: new File([turned], 'turn.jpg', {type: 'image/jpeg'}), challenge: c.challenge});
  } catch (e) {
    $('prompt').hidden = true;
    render({status: 'error', message: 'Could not take the photo (' + e.message + ').'});
  }
}

// Hands-free: after two sightings of a face in a row, check in once. The next automatic
// check-in waits until the frame has been empty, so one person is not scanned over and over.
async function watch() {
  if (hands.checked && camera.ready && ['ready', 'recorded', 'already', 'rejected', 'review', 'error'].includes(app.dataset.state)) {
    try {
      const data = new FormData();
      data.append('photo', await camera.grab(undefined, 640), 'probe.jpg');
      const r = await (await fetch(app.dataset.url + '/probe', {method: 'POST', body: data})).json();
      seen = r.face ? seen + 1 : 0;
      if (!r.face) armed = true;
      if (armed && seen >= 2 && app.dataset.state === 'ready' && !shoot.disabled) { seen = 0; await capture(); }
    } catch (e) { seen = 0; }
  }
  setTimeout(watch, 1200);
}

function answer(isMe) {
  $('yes').disabled = $('no').disabled = true;
  send(app.dataset.url + '/confirm', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                      body: JSON.stringify({token, is_me: isMe})})
    .finally(() => { $('yes').disabled = $('no').disabled = false; });
}

shoot.onclick = capture;
$('photo').onchange = e => { const f = e.target.files[0]; if (f) checkIn(f, f.name); };
$('yes').onclick = () => answer(true);
$('no').onclick = () => answer(false);
$('again').onclick = reset;
hands.onchange = () => { armed = true; seen = 0; };

// ---------- session clock ----------
const timer = $('timer'), closes = Date.parse(timer.dataset.closes);
function clock() {
  const s = Math.max(0, Math.round((closes - Date.now()) / 1000));
  timer.textContent = s ? Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0') + ' left' : 'session closed';
  timer.classList.toggle('over', !s);
}
clock(); setInterval(clock, 1000);
watch();
