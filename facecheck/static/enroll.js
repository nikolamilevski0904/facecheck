"use strict";
const STEPS = ['Look at the camera', 'Turn head slightly left', 'Turn head slightly right',
               'Tilt head slightly up', 'Neutral again'];
const needed = +$('enroll').dataset.needed;
let photos = [], done = false;

const camera = Camera($('video'), $('cams'), () => screen(), e => {
  $('instruction').textContent = 'Camera not available (' + e.name + ')';
});

function screen() {
  const full = photos.length >= needed;
  $('step').textContent = done ? 'Done' : 'Photo ' + Math.min(photos.length + 1, needed) + ' of ' + needed;
  $('instruction').textContent = done ? 'Enrolled' : full ? 'All photos taken' : STEPS[photos.length];
  $('take').hidden = full || done; $('save').hidden = !full || done;
  $('take').disabled = !camera.ready;
}

async function post(url, data) {
  const response = await fetch(url, {method: 'POST', body: data});
  if (!response.ok) throw new Error(response.status === 403 ? 'signed out, sign in again' : 'server ' + response.status);
  return response.json();
}

$('take').onclick = async () => {
  if (!$('consent').checked) { $('message').textContent = 'Confirm the signed consent form first.'; return; }
  $('take').disabled = true; $('message').textContent = 'Checking …';
  try {
    const blob = await camera.grab(), data = new FormData();
    data.append('photo', blob, 'enroll.jpg');
    const r = await post('/students/probe', data);
    if (r.code === 'ok') { photos.push(blob); $('message').textContent = 'Good.'; }
    else $('message').textContent = 'Not usable (' + r.code.replace(/_/g, ' ') + '). Try again.';
  } catch (e) { $('message').textContent = 'Failed: ' + e.message; }
  screen();
};

$('form').onsubmit = async event => {
  event.preventDefault();
  if (done || photos.length < needed) return;
  $('save').disabled = true;
  try {
    const data = new FormData($('form'));
    photos.forEach((p, i) => data.append('photos', p, 'enroll' + i + '.jpg'));
    const r = await post('/students/enroll', data);
    $('message').textContent = r.message;
    if (r.ok) { done = true; photos = []; }
  } catch (e) { $('message').textContent = 'Failed: ' + e.message; }
  $('save').disabled = false;
  screen();
};

// a different student code means different photos
$('person').onchange = $('restart').onclick = () => { photos = []; done = false; $('message').textContent = ''; screen(); };
screen();
