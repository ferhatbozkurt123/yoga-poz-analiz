// Run with node --test tests/voice_coach.test.js
const { test } = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const source = readFileSync(join(__dirname, '../static/studio/voice-coach.js'), 'utf8');

function fixture() {
  let now = 0, task = null;
  const events = [];
  const VoiceCoach = vm.runInNewContext(source + '\nVoiceCoach', {
    performance: { now: () => now },
    setTimeout(fn, ms) { task = {fn, at: now + ms}; return task; },
    clearTimeout(id) { if (task === id) task = null; }
  });
  const synth = {
    getVoices: () => [{lang:'tr-TR', localService:true}, {lang:'en-US'}],
    speak(u) {
      assert.match(u.lang, /^en(-|$)/i);
      events.push(u.text);
    },
    cancel() { events.push('cancel'); }
  };
  const coach = new VoiceCoach(synth, class {constructor(text){ this.text = text; }},
    () => {}, () => events.push('error'));
  coach.enable(true);
  function tick(ms) {
    const end = now + ms;
    while (task && task.at <= end) {
      const {fn, at} = task;
      task = null;
      now = at;
      fn();
    }
    now = end;
  }
  function frames(count, cues, name='Warrior pose') {
    for (let i = 0; i < count; ++i) {
      coach.update(name, name, cues, true);
      tick(160);
    }
  }
  return {coach, synth, tick, events, frames};
}

test('long utterances and even a replay request cannot start an overlapping command', () => {
  const {coach,tick,events} = fixture();
  coach.update('test','Pose',['One','Two','Two']);
  tick(22000);
  coach.replay();
  assert.deepEqual(events,['Pose.']);
  coach.active.onend();
  tick(649);
  assert.deepEqual(events,['Pose.']);
  tick(1);
  tick(30000);
  assert.deepEqual(events,['Pose.','One']);
  coach.active.onend();
  tick(1250);
  coach.active.onend();
  tick(60000);
  assert.deepEqual(events,['Pose.','One','Two']);
});

test('continuous frames replace stale cues, wait for stability, and pause after each cue', () => {
  const {coach,frames,events} = fixture();
  frames(3,['Wrong']);
  assert.deepEqual(events,[]);
  frames(20,['A','B']);
  coach.active.onend();
  frames(6,['A','B']);
  assert.deepEqual(events,['Warrior pose.','A']);
  frames(90,['C','D']);
  assert.deepEqual(events,['Warrior pose.','A']);
  coach.active.onend();
  frames(13,['C','D']);
  assert.deepEqual(events,['Warrior pose.','A']);
  frames(2,['C','D']);
  assert.deepEqual(events,['Warrior pose.','A','C']);
});

test('a new sample waits for the active command and drops old pending instructions', () => {
  const {coach,events,tick} = fixture();
  coach.update('a','A',['old']);
  coach.reset();
  coach.update('b','B',['new']);
  tick(5000);
  assert.deepEqual(events,['A.']);
  coach.active.onend();
  tick(1000);
  coach.active.onend();
  tick(2000);
  assert.deepEqual(events,['A.','B.','new']);
});

test('short tracking loss is quiet and old angles never play over an uncertain pose', () => {
  const {coach,events,frames} = fixture();
  frames(10,['Pending']);
  frames(3,['Step into the frame'],'');
  coach.active.onend();
  frames(8,['Step into the frame'],'');
  assert.deepEqual(events,['Warrior pose.']);
  frames(8,['Step into the frame'],'');
  assert.deepEqual(events,['Warrior pose.','Step into the frame']);
});

test('cancel only on explicit mute/stop; ignore callbacks from a canceled utterance', () => {
  const {coach,events,tick} = fixture();
  coach.update('a','A',['B']);
  const first=coach.active;
  coach.enable(false);
  tick(10000);
  coach.enable(true);
  first.onend();
  first.onerror();
  assert.equal(coach.active.text,'A.');
  coach.reset(true);
  tick(10000);
  assert.deepEqual(events,['A.','cancel','A.','cancel']);
});

test('do not talk through an occupied engine or retry a speech error in every frame', () => {
  const {coach,events,tick,synth} = fixture();
  synth.speaking=true;
  coach.update('a','',['One']);
  tick(650);
  assert.deepEqual(events,[]);
  synth.speaking=false;
  tick(200);
  coach.active.onerror();
  coach.update('a','',['One']);
  tick(2000);
  assert.deepEqual(events,['One','error']);
  coach.replay();
  assert.deepEqual(events,['One','error','One']);
});

test('repeat an unchanged live correction only after time to act; never play a frozen frame', () => {
  const {coach,events,tick,frames} = fixture();
  frames(8,['One']);
  coach.active.onend();
  frames(7,['One']);
  coach.active.onend();
  frames(90,['One']);
  assert.deepEqual(events,['Warrior pose.','One']);
  frames(8,['One']);
  assert.deepEqual(events,['Warrior pose.','One','One']);
  coach.active.onend();
  tick(30000);
  assert.deepEqual(events,['Warrior pose.','One','One']);
});

test('prefers a local US English voice even when another language is the default', () => {
  const {coach, synth} = fixture();
  const american = {lang:'en-US', localService:true};
  synth.getVoices = () => [{lang:'tr-TR', localService:true, default:true},
    {lang:'en-GB', localService:true}, {lang:'en-US'}, american];
  coach.update('test','Tree pose',[]);
  assert.equal(coach.active.voice, american);
  assert.equal(coach.active.lang, 'en-US');
});

test('uses another English accent when available and rechecks late-loading voices', () => {
  const {coach, synth, tick} = fixture();
  synth.getVoices = () => [];
  coach.update('test','Triangle pose',['Hold this position.']);
  assert.equal(coach.active.lang, 'en-US');
  assert.equal(coach.active.voice, undefined);
  const british = {lang:'en_GB', localService:true};
  synth.getVoices = () => [{lang:'tr-TR'}, british];
  coach.active.onend();
  tick(650);
  assert.equal(coach.active.voice, british);
  assert.equal(coach.active.lang, 'en-GB');
});

test('does not explicitly select a non-English voice', () => {
  const {coach, synth} = fixture();
  synth.getVoices = () => [{lang:'tr-TR', localService:true}];
  coach.update('test','Warrior pose',[]);
  assert.equal(coach.active.voice, undefined);
  assert.equal(coach.active.lang, 'en-US');
});

test('uses a conversational English voice when novelty voices come first', () => {
  const {coach, synth} = fixture();
  const voice = {lang:'en-US', name:'Samantha', localService:true};
  synth.getVoices = () => [{lang:'en-US', name:'Albert', localService:true},
    {lang:'tr-TR', name:'Default', default:true, localService:true}, voice];
  coach.update('test','Butterfly pose',[]);
  assert.equal(coach.active.voice, voice);
});
