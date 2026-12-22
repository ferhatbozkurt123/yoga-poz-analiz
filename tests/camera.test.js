// Run with node --test tests/camera.test.js. No webcam or server required.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const source = readFileSync(join(__dirname,'../static/studio/camera.js'),'utf8');

function fixture(videoWidth=1280, videoHeight=720) {
  let time=0, frame=0, callback, pending, cleared=0, active=true;
  const sent=[], shown=[];
  const fps={}, controller=new AbortController();
  const video={
    videoWidth,videoHeight,readyState:4,
    requestVideoFrameCallback(fn){ callback=fn;return frame; },
    cancelVideoFrameCallback(){ active=false; }
  };
  const preview={getContext:()=>({clearRect(){ cleared++; }})};
  const input={getContext:()=>({drawImage(){}}),toBlob(cb){cb(frame)}};
  const track=vm.runInNewContext(source+'\ntrackCamera',{
    document:{hidden:false,createElement:()=>input},performance:{now:()=>time},
    setTimeout:()=>1,clearTimeout:()=>{}
  });
  track({
    video,preview,fps,signal:controller.signal,
    predict(n){sent.push(n);return new Promise(resolve=>{pending=resolve});},
    onResult(data){shown.push(data)},onError(error){throw error}
  });
  const settle=()=>new Promise(resolve=>setImmediate(resolve));
  return {sent,shown,input,preview,fps,controller,
    get active(){return active},get clears(){return cleared},
    async tick(){time+=1000/30;callback(time,{presentedFrames:++frame});await settle()},
    async reply(){pending({no_pose:true});await settle()}
  };
}
test('slow analysis processes the newest frame without a backlog',async()=>{
  const f=fixture();
  for(let i=0;i<6;i++)await f.tick();
  assert.deepEqual(f.sent,[1]);
  await f.reply();
  assert.deepEqual(f.sent,[1,6]);
  assert.equal(f.preview.width,640);
  assert.equal(f.preview.height,360);
  assert.equal(f.clears,1);
});
test('portrait frames and their overlays keep the aspect ratio without upscaling',async()=>{
  for (const [width,height,expected] of [[1080,1920,[360,640]],[240,320,[240,320]]]) {
    const f=fixture(width,height);
    await f.tick();
    assert.deepEqual([f.input.width,f.input.height],expected);
    assert.deepEqual([f.preview.width,f.preview.height],expected);
    await f.reply();
    f.controller.abort();
  }
});
test('closing a session cancels frame callbacks and discards late results',async()=>{
  const f=fixture();
  await f.tick();await f.tick();
  f.controller.abort();
  await f.reply();
  assert.equal(f.active,false);
  assert.deepEqual(f.sent,[1]);
  assert.equal(f.shown.length,0);
  assert.equal(f.clears,0);
});
test('preview FPS and response rate stay independent',async()=>{
  const f=fixture();
  for(let i=1;i<=31;i++){await f.tick(); if(i%5===0)await f.reply();}
  assert.match(f.fps.textContent,/30 FPS · Analysis [56]\/s/);
});
