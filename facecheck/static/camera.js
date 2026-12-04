"use strict";
// Shared camera handling for the check-in and enrollment screens.
const $ = id => document.getElementById(id);

function Camera(video, select, onReady, onFail) {
  let stream = null;
  const self = {ready: false};
  const stop = () => stream && stream.getTracks().forEach(t => t.stop());

  async function start(deviceId) {
    self.ready = false; stop();
    stream = await navigator.mediaDevices.getUserMedia(
      {video: {deviceId: {exact: deviceId}, width: {ideal: 1920}, height: {ideal: 1080}}});
    video.srcObject = stream;
    await video.play();
    wait(stream);
  }

  // Ready only once real frames arrive (a starting camera can report a 2x2 or black picture),
  // then give auto-exposure a moment to settle.
  function wait(s) {
    if (s !== stream) return;                               // camera was switched meanwhile
    if (video.videoWidth < 120) { setTimeout(() => wait(s), 200); return; }
    setTimeout(() => { if (s === stream) { self.ready = true; onReady(); } }, 1500);
  }

  async function init() {
    (await navigator.mediaDevices.getUserMedia({video: true})).getTracks().forEach(t => t.stop());  // permission, so names are visible
    const list = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
    list.forEach((d, i) => select.add(new Option(d.label || 'Camera ' + (i + 1), d.deviceId)));
    const pick = list.find(d => d.deviceId === localStorage.getItem('camera'))
              || list.find(d => !/integrated|built-?in/i.test(d.label)) || list[0];   // prefer the external camera
    select.value = pick.deviceId;
    await start(pick.deviceId);
  }

  // Draw the current frame (not mirrored) into a canvas and return it as JPEG.
  self.grab = (canvas = document.createElement('canvas'), width = video.videoWidth) => {
    canvas.width = width; canvas.height = Math.round(width * video.videoHeight / video.videoWidth);
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise(done => canvas.toBlob(done, 'image/jpeg', 0.95));
  };

  select.onchange = () => { localStorage.setItem('camera', select.value); start(select.value).catch(onFail); };
  init().catch(onFail);
  return self;
}
