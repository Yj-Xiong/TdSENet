"use strict";

const $ = id => document.getElementById(id);
const languages = window.listeningExamples.languages;
const labels = {
  noisy: "Noisy input", clean: "Clean reference", cmgan: "CMGAN",
  primek: "PrimeK-Net", mp_senet: "MP-SENet", mp_senet_loc: "MP-SENet + LocConformer",
  td_senet: "Td-SENet",
  tf_conformer: "TF-Conformer", tf_locoformer: "TF-Locoformer"
};
const playIcon = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.5v15L20 12Z"/></svg>';
const pauseIcon = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5h4.5v14H6zM14 5h4.5v14H14z"/></svg>';
const arrow = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>';
let language = "zh";
let mode = "models";
let pairIndex = 0;
let view = "wave";
let clip;
let active = "td_senet";
let alternate = "noisy";
let looping = false;
let playing = false;
let position = 0;
let frame;
let generation = 0;
let request = 0;
let context;
let buffers = new Map();
let source;
let startTime;
let media;
const webAudio = location.protocol !== "file:" && (window.AudioContext || window.webkitAudioContext);

function formatTime(seconds) {
  return "0:" + seconds.toFixed(1).padStart(4, "0");
}

function snr(item) {
  return String(Math.round(item.input_snr_db * 10) / 10).replace("-", "−") + " dB";
}

function mark(selector, key, value) {
  document.querySelectorAll(selector).forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset[key] === value));
  });
}

function drawRibbon() {
  const canvas = $("ribbon");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio,ratio);
  // Two interleaved line families trace the contours of the header illustration.
  for (const [phase, color, slope] of [[0, "#235cef", 1], [1.13, "#ed354d", -1]]) {
    const ink = ctx.createLinearGradient(0, 0, w, 0);
    ink.addColorStop(0, color+"36");
    ink.addColorStop(.5, color);
    ink.addColorStop(1, color+"80");
    ctx.strokeStyle = ink;
    ctx.lineWidth = .95;
    for (let line = 0; line < 49; line++) {
      const t = line / 48;
      ctx.globalAlpha = .21 + .47 * Math.pow(Math.cos(t * Math.PI), 2);
      ctx.beginPath();
      for (let i = 0; i <= 450; i++) {
        const x = i / 450;
        const envelope = Math.pow(Math.sin(x * Math.PI), 1.6);
        const wave = Math.sin(11.6 * x + 2.4 * t + phase);
        const harmonic = Math.cos(20 * x - 2.5 * t + phase);
        const y = .51 + envelope * (.215 * wave + .104 * harmonic + .32 * (t - .5) * slope)
                + .036 * Math.sin(9 * x + 2 * t + phase);
        ctx.lineTo(x * w, y * h);
      }
      ctx.stroke();
    }
  }
}

function drawWaves() {
  if (view !== "wave") return;
  for (const canvas of $("tracks").querySelectorAll("canvas")) {
    const key = canvas.closest("button").dataset.track;
    const peaks = clip.peaks[key];
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = w*ratio;
    canvas.height = h*ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio,ratio);
    const colors = {noisy: "#e4495b", td_senet: "#205cf2", clean: "#657fa9"};
    ctx.fillStyle = colors[key] || (key === active ? "#335abc" : "#6980a8");
    const num = Math.max(1,Math.floor(w/2.5));
    for (let i=0;i<num;i++) {
      const lo = Math.floor(i*peaks.length/num);
      const hi = Math.ceil((i+1)*peaks.length/num);
      const peak = Math.max(...peaks.slice(lo,hi));
      const size = Math.max(1,peak/255 * (h-2));
      ctx.fillRect(i*w/num,(h-size)/2,1.7,size);
    }
  }
}

function updateView() {
  mark("[data-view]","view",view);
  $("mixer").classList.toggle("spec",view === "spec");
  $("axis").innerHTML = view === "spec"
    ? "<span>0–8 kHz</span><span>"+clip.duration_seconds.toFixed(1)+" s</span>"
    : "<span>0 s</span><span>"+clip.duration_seconds.toFixed(1)+" s</span>";
  $("description").textContent = view === "spec"
    ? "Linear frequency, 0 kHz at the bottom and 8 kHz at the top. Every track shares one dB scale."
    : "Select a row to listen. Switch tracks at the same position, or press A to compare with Td-SENet.";
  if (view === "spec") {
    $("tracks").style.setProperty("--spec",'url("'+clip.spectrum+'?v=dns112")');
    $("tracks").style.setProperty("--specRows",(clip.order.length*100)+'%');
  }
  drawWaves();
}

function renderState() {
  $("play").innerHTML = playing ? pauseIcon : playIcon;
  $("play").setAttribute("aria-label",playing ? "Pause" : "Play");
  $("loop").setAttribute("aria-pressed",String(looping));
  $("mixer").classList.toggle("looping",looping);
  const pivot = featuredArm(clip);
  const target = active === pivot ? alternate : pivot;
  $("ab").title = "Switch to " + labels[target] + " (A)";
  $("ab").setAttribute("aria-label","A/B · " + $("ab").title);
  mark(".track","track",active);
  for (const row of $("tracks").children) {
    const selected = row.dataset.track === active;
    row.querySelector(".indicator").innerHTML = selected && playing ? pauseIcon : playIcon;
    row.setAttribute("aria-label",(selected && playing ? "Pause " : "Play ") + labels[row.dataset.track]);
  }
  $("download").href = clip.tracks[active];
  $("download").download = clip.language+"-"+clip.id+"-"+active+".wav";
  $("download").textContent = "Download " + labels[active] + " WAV ↓";
  drawWaves();
}

function progress() {
  $("seek").value = position;
  $("now").textContent = formatTime(position);
  $("mixer").style.setProperty("--progress",position/clip.duration_seconds*100+"%");
  $("mixer").style.setProperty("--visible",position > 0 ? 1 : 0);
}

function currentTime() {
  if (!playing) return position;
  if (media && media.readyState >= 1) return media.currentTime;
  if (!source) return position;
  const time = Math.max(0, context.currentTime - startTime);
  const [a,b] = clip.focus;
  return looping && time >= b ? a + (time-a)%(b-a) : Math.min(clip.duration_seconds,time);
}

function tick() {
  if (!playing) return;
  position = currentTime();
  if (media && looping && position >= clip.focus[1]) {
    position = clip.focus[0];
    media.currentTime = position;
  }
  progress();
  frame = requestAnimationFrame(tick);
}

function halt() {
  ++request;
  cancelAnimationFrame(frame);
  position = currentTime();
  playing = false;
  if (source) {
    source.onended = null;
    source.stop();
    source.disconnect();
    source = null;
  }
  if (media) {
    media.onended = media.onerror = null;
    media.pause();
    media = null;
  }
}

function atEnd() {
  halt();
  position = looping ? clip.focus[0] : 0;
  progress();
  renderState();
  if (looping) play();
}

function loadBuffer(track) {
  if (!buffers.has(track)) {
    const cache = buffers;
    const task = fetch(clip.tracks[track]).then(r => {
      if (!r.ok) throw Error("WAV unavailable");
      return r.arrayBuffer();
    }).then(bytes => context.decodeAudioData(bytes)).catch(err => {
      cache.delete(track);
      throw err;
    });
    cache.set(track,task);
  }
  return buffers.get(track);
}

function reportFailure(ticket) {
  if (ticket !== request) return;
  halt();
  $("error").hidden = false;
  $("error").textContent = "Could not play this recording. Press play to retry or download the WAV in Sample details.";
  renderState();
}

async function play() {
  if (playing) return;
  if (position >= clip.duration_seconds - .005) position = 0;
  if (looping && (position < clip.focus[0] || position >= clip.focus[1])) position = clip.focus[0];
  const ticket = ++request;
  const group = generation;
  playing = true;
  $("error").hidden = true;
  renderState();
  progress();
  try {
    if (webAudio) {
      context ||= new webAudio();
      const [buffer] = await Promise.all([loadBuffer(active),context.resume()]);
      if (ticket !== request || group !== generation) return;
      const gain = context.createGain();
      gain.gain.value = clip.playbackGain;
      source = context.createBufferSource();
      source.buffer = buffer;
      source.loop = looping;
      [source.loopStart,source.loopEnd] = clip.focus;
      source.connect(gain).connect(context.destination);
      source.onended = atEnd;
      startTime = context.currentTime - position;
      source.start(0, position);
      for (const key of clip.order) loadBuffer(key).catch(() => {});
    } else {
      // Local file previews use the native media element, which can open relative WAVs.
      media = new Audio(clip.tracks[active]);
      media.onended = atEnd;
      media.onerror = () => reportFailure(ticket);
      media.currentTime = position;
      await media.play();
      if (ticket !== request) return;
    }
    tick();
  } catch {
    reportFailure(ticket);
  }
}

function pause() {
  halt();
  renderState();
  progress();
}

function selectTrack(key, start) {
  if (active === key && playing && start) return pause();
  const resume = playing || start;
  halt();
  active = key;
  if (key !== featuredArm(clip)) alternate = key;
  $("error").hidden = true;
  if (resume) play();
  else renderState();
}

function seek(time) {
  const resume = playing;
  halt();
  position = Math.max(0,Math.min(time,clip.duration_seconds));
  if (position < clip.focus[0] || position >= clip.focus[1]) looping = false;
  renderState();
  progress();
  if (resume) play();
}

function compare() {
  selectTrack(active === "td_senet" ? alternate : "td_senet",true);
}

function crosslingualScenarios() {
  return window.listeningExamples.crosslingual?.scenarios ?? [];
}

function activeScenario() {
  const list = crosslingualScenarios();
  return list[pairIndex] ?? list[0];
}

function featuredArm(item) {
  return item.order.indexOf("td_senet") >= 0 ? "td_senet" : "mp_senet_loc";
}

function setSample(item) {
  if (clip === item) return;
  const resume = playing;
  halt();
  generation++;
  clip = item;
  buffers = new Map();
  active = featuredArm(clip);
  const star = featuredArm(clip);
  const rivals = clip.order.filter(k => k!=="noisy" && k!=="clean" && k!==star);
  alternate = rivals.sort((a,b)=>clip.metrics[b].pesq-clip.metrics[a].pesq)[0];
  position = 0;
  looping = false;
  $("error").hidden = true;
  $("seek").max = clip.duration_seconds;
  $("end").textContent = formatTime(clip.duration_seconds);
  const [a,b] = clip.focus;
  $("mixer").style.setProperty("--from",100*a/clip.duration_seconds+"%");
  $("mixer").style.setProperty("--length",100*(b-a)/clip.duration_seconds+"%");
  $("loop").title = "Repeat "+a.toFixed(2)+"–"+b.toFixed(2)+" s";
  $("focus").textContent = "Loop detail repeats "+a.toFixed(2)+"–"+b.toFixed(2)+" s, a speech segment selected by comparing waveform errors against the clean reference.";
  const ablation = mode === "ablation";
  const crossing = mode === "crosslingual";
  labels.td_senet = ablation ? "LocConformer" : "Td-SENet";
  $("selection").textContent = crossing
    ? "Paired excerpts from the cross-lingual study. Vanilla MP-SENet is contrasted with the same backbone hosting the LocConformer block."
    : ablation
    ? "These examples compare three time–frequency blocks in Td-SENet. LocConformer is the block used in the full model. The clips were selected for a large PESQ gain over TF-Conformer."
    : "These examples were selected for higher PESQ and STOI than both baselines. Each system was trained on the test language.";
  $("weights").textContent = clip.order.filter(key => key!=="noisy" && key!=="clean").map(key => labels[key]+" · "+
    (ablation ? "SHA-256 "+clip.checkpoints[key].slice(0,12)
     : crossing ? clip.checkpoints[key].split("/").slice(-2).join("/")
     : languages[language].weights[key])).join("   /   ");
  $("hint").textContent = crossing ? "Train and test languages differ; watch how much survives the transfer."
    : ablation ? "Only the time–frequency block changes between systems." : "Loop detail repeats a short passage for closer comparison.";
  $("method-label").textContent = crossing ? "System" : ablation ? "TF block" : "Model";
  $("tracks").innerHTML = clip.order.map((k,i) => {
    const hero = featuredArm(clip);
    const m = clip.metrics[k];
    const name = labels[k];
    return '<button class="track '+(k===hero?"ours":"")+'" data-track="'+k+'">'+
      '<span class="track-label"><span class="indicator"></span>'+name+'</span>'+
      '<span class="signal" style="--slice:'+(i*100/(clip.order.length-1)).toFixed(4)+'%"><canvas aria-hidden="true"></canvas></span>'+
      '<span class="metric">'+(m?m.pesq.toFixed(2):"—")+'</span>'+
      '<span class="metric">'+(m?(100*m.stoi).toFixed(2)+"%":"—")+'</span></button>';
  }).join("");
  mark(".sample","id",clip.id);
  updateView();
  renderState();
  progress();
  if (resume) play();
}

function changeGroup() {
  const group = languages[language];
  const crossing = mode === "crosslingual";
  const scenarios = crosslingualScenarios();

  mark("[data-mode]", "mode", mode);
  const storyboard = $("cxlPanel");
  if (storyboard) storyboard.hidden = !crossing;

  // The language tabs belong to the monolingual studies; the cross-lingual
  // study chooses a training/testing pair instead.
  $("langBar").hidden = crossing;
  $("groupsWrap").hidden = !crossing;

  let choices;
  if (crossing) {
    if (pairIndex >= scenarios.length) pairIndex = 0;
    const scene = activeScenario();
    $("groups").innerHTML = scenarios.map((s, i) =>
      '<button class="grp" data-group="' + i + '" aria-pressed="' +
      (i === pairIndex) + '"><span class="dot"></span>' + s.trainer_label +
      '<span class="sep">&rarr;</span>' + s.tester_label + '</button>').join("");
    $("dataset").textContent = scene.trainset + " \u2192 " + scene.testset;
    choices = scene.clips;
  } else {
    mark("[data-lang]", "lang", language);
    $("dataset").textContent = group.dataset;
    choices = mode === "models" ? group.models : [group.ablation];
  }

  $("samples").innerHTML = choices.map(item =>
    '<button class="sample" data-id="' + item.id + '"><span><strong>' + item.id +
    '</strong><small>' + snr(item) + ' \u00b7 ' + item.duration_seconds.toFixed(1) +
    ' s</small></span>' + arrow + '</button>').join("");
  if (choices.length === 1) $("samples").firstElementChild.disabled = true;

  const selected = choices.find(c => c === clip) || choices[0];
  setSample(selected);
  mark(".sample", "id", selected.id);
}

document.querySelectorAll("[data-mode]").forEach(button => button.onclick = () => {
  if (button.dataset.mode !== mode) {
    mode = button.dataset.mode;
    $("groups").onclick = event => {
  const button = event.target.closest(".grp");
  if (!button) return;
  const next = Number(button.dataset.group);
  if (next === pairIndex) return;
  pairIndex = next;
  changeGroup();
};
changeGroup();
  }
});
document.querySelectorAll("[data-lang]").forEach(button => button.onclick = () => {
  if (button.dataset.lang !== language) {
    language = button.dataset.lang;
    changeGroup();
  }
});
document.querySelectorAll("[data-view]").forEach(button => button.onclick = () => {
  view = button.dataset.view;
  updateView();
});
$("samples").onclick = event => {
  const button = event.target.closest(".sample");
  if (!button) return;
  const bag = mode === "models" ? languages[language].models
    : mode === "ablation" ? [languages[language].ablation]
    : (window.listeningExamples.crosslingual?.scenarios ?? []).flatMap(s => s.clips);
  const hit = bag.find(x => x.id === button.dataset.id);
  if (hit) setSample(hit);
};
$("tracks").onclick = event => {
  const row = event.target.closest(".track");
  if (row) selectTrack(row.dataset.track,true);
};
$("ab").onclick = compare;
$("play").onclick = () => playing ? pause() : play();
$("seek").oninput = event => seek(Number(event.target.value));
$("loop").onclick = () => {
  const resume = playing;
  halt();
  looping = !looping;
  if (looping) position = clip.focus[0];
  if (looping || resume) play();
  else renderState();
};
document.addEventListener("keydown", event => {
  if (event.altKey || event.metaKey || event.ctrlKey || event.target.matches("input,textarea,select")) return;
  if (event.key.toLowerCase() === "a") compare();
  if (event.code === "Space" && !event.target.matches("button,summary,a")) {
    event.preventDefault();
    $("play").click();
  }
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    seek(currentTime() + (event.key === "ArrowLeft" ? -1 : 1));
  }
});
window.addEventListener("resize", () => { drawWaves(); drawRibbon(); });
changeGroup();
drawRibbon();
