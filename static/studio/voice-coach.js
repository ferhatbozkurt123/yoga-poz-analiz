'use strict';

// Submit only one utterance at a time. Pending instructions come from the
// latest frame, not an accumulating list of corrections from past frames.
class VoiceCoach {
  constructor(synthesis, Utterance, onChange, onError) {
    this.synthesis = synthesis;
    this.Utterance = Utterance;
    this.onChange = onChange;
    this.onError = onError;
    this.enabled = false;
    this.active = null;
    this.readyAt = 0;
    this.reset();
  }

  reset(interrupt = false) {
    clearTimeout(this.timer);
    this.items = [];
    this.spoken = new Map();
    this.failed = false;
    this.live = false;
    this.context = null;
    if (interrupt && this.active) {
      this.active = null;
      this.synthesis.cancel();
      this.readyAt = 0;
    }
    this.onChange(this.active?.text);
  }

  enable(enabled) {
    this.enabled = enabled;
    if (enabled) {
      this.replay();
      return;
    }
    clearTimeout(this.timer);
    if (this.active) {
      this.active = null;
      this.synthesis.cancel();
    }
    this.readyAt = 0;
    this.onChange();
  }

  replay() {
    if (this.active) return;
    this.failed = false;
    this.spoken.clear();
    this.pump();
  }

  update(context, label, cues, live = false) {
    const now = performance.now();
    const keep = this.context === context && (!live || now - this.lastFrame < 1400);
    const previous = keep ? this.items : [];
    this.context = context;
    this.live = live;
    this.lastFrame = now;
    const lines = label ? [label + '.', ...cues] : cues;
    this.items = [...new Set(lines)].map(text => {
      const current = previous.find(item => item.text === text);
      if (current) return current;
      const intro = text === label + '.';
      return {
        text, since: now, intro,
        delay: live ? (label ? 750 : 2100) : 0,
        repeat: live && !intro && label && context !== 'aligned' ? 15000 : Infinity
      };
    });
    this.pump();
  }

  pump() {
    clearTimeout(this.timer);
    if (!this.enabled || this.failed || this.active || !this.items.length) return;
    const now = performance.now();
    if (this.live && now - this.lastFrame > 1400) return;
    const due = item => Math.max(item.since + item.delay,
      this.spoken.has(item.text) ? this.spoken.get(item.text) + item.repeat : 0);
    const candidates = this.items.filter(item => due(item) <= now);
    // Deliver previously unheard instructions before a repeat.
    const next = candidates.find(item => !this.spoken.has(item.text)) || candidates[0];
    if (now < this.readyAt || !next) {
      const target = Math.max(this.readyAt, Math.min(...this.items.map(due)));
      if (Number.isFinite(target)) this.timer = setTimeout(() => this.pump(), Math.max(1, target - now));
      return;
    }
    // Some engines still report speaking for a moment after the end event.
    if (this.synthesis.speaking || this.synthesis.pending) {
      this.timer = setTimeout(() => this.pump(), 120);
      return;
    }
    const u = new this.Utterance(next.text);
    u.lang = 'en-US';
    u.rate = .96;
    // Voices can load asynchronously. Check again for every utterance.
    const english = this.synthesis.getVoices().filter(v => /^en([-_]|$)/i.test(v.lang));
    const american = v => /^en[-_]US$/i.test(v.lang);
    // macOS can list novelty voices ahead of its conversational voices.
    const local = english.filter(v => v.localService);
    const selected = local.find(v => american(v) && /\b(Samantha|Ava|Allison|Alex|Evan|Zira|Aria)\b/i.test(v.name))
      || local.find(v => american(v) && v.default)
      || local.find(v => /\b(Daniel|Karen|Moira|Serena)\b/i.test(v.name))
      || local.find(american) || local[0] || english.find(american) || english[0];
    if (selected) {
      u.voice = selected;
      u.lang = selected.lang.replace('_', '-');
    }
    const spoken = this.spoken;
    const gap = next.intro ? 650 : this.live ? 2200 : 1250;
    this.active = u;
    this.onChange(u.text);
    u.onend = () => {
      if (this.active !== u) return;
      this.active = null;
      const finished = performance.now();
      spoken.set(next.text, finished);
      this.readyAt = finished + gap;
      this.onChange();
      this.pump();
    };
    u.onerror = error => {
      if (this.active !== u) return;
      this.active = null;
      this.failed = true;
      this.onChange();
      this.onError(error?.error);
    };
    try { this.synthesis.speak(u); }
    catch { u.onerror(); }
  }
}
