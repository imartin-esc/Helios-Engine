// Auto quality: the preset choice from measured frame times (pure logic, no GPU).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AutoQualityController, initialQualityGuess } from '../packages/helios/src/core/AutoQuality.ts';
import type { QualityPreset } from '../packages/helios/src/render/RenderSettings.ts';

/** Run frames through a controller whose GPU takes cost[preset] ms per frame; returns every switch. */
function simulate(c: AutoQualityController, cost: Record<QualityPreset, number>, frames: number): QualityPreset[] {
  const switches: QualityPreset[] = [];
  for (let i = 0; i < frames; i++) {
    const next = c.sample(cost[c.preset] * (0.95 + 0.1 * ((i * 7919) % 13) / 13));
    if (next) switches.push(next);
  }
  return switches;
}

test('auto quality: a fast GPU climbs to High and stays there', () => {
  const c = new AutoQualityController('medium');
  const switches = simulate(c, { low: 1, medium: 2, high: 5, ultra: 14 }, 600);
  assert.deepEqual(switches, ['high']);
  assert.equal(c.phase, 'monitoring');
});

test('auto quality: a slow GPU steps down until a preset fits, without bouncing back', () => {
  const c = new AutoQualityController('medium');
  // 60 fps budget ≈ 14.2 ms of GPU time: Medium (20 ms) is too slow, Low fits.
  const switches = simulate(c, { low: 7, medium: 20, high: 50, ultra: 120 }, 1000);
  assert.deepEqual(switches, ['low']);
  assert.equal(c.preset, 'low');
});

test('auto quality: it tries one step up, and comes back down if that was too much', () => {
  const c = new AutoQualityController('medium');
  // Medium leaves room (4 ms < 40% of the budget) but High is over budget.
  const switches = simulate(c, { low: 2, medium: 4, high: 18, ultra: 40 }, 1000);
  assert.deepEqual(switches, ['high', 'medium']);
  assert.equal(c.phase, 'monitoring');
});

test('auto quality: monitoring steps down only on sustained overload, and a restart recalibrates', () => {
  const c = new AutoQualityController('high');
  const cost = { low: 2, medium: 5, high: 10, ultra: 30 };
  simulate(c, cost, 200);
  assert.equal(c.preset, 'high');
  // A heavier view: 16 ms is over budget but within the 25% margin, so it stays.
  cost.high = 16;
  assert.deepEqual(simulate(c, cost, 400), []);
  // Much heavier: steps down.
  cost.high = 25;
  assert.deepEqual(simulate(c, cost, 400), ['medium']);
  // A lighter scene after a restart may climb again.
  cost.high = 10;
  c.restart();
  assert.deepEqual(simulate(c, cost, 400), ['high']);
});

test('auto quality: limits, a 30 fps target and no step up without GPU timings', () => {
  assert.deepEqual(simulate(new AutoQualityController('high', { maxPreset: 'medium' }), { low: 1, medium: 1, high: 1, ultra: 1 }, 300), []);
  const thirty = new AutoQualityController('medium', { targetFps: 30 });
  assert.deepEqual(simulate(thirty, { low: 5, medium: 20, high: 26, ultra: 80 }, 600), []);
  const blind = new AutoQualityController('medium', {}, false);
  assert.deepEqual(simulate(blind, { low: 1, medium: 1, high: 1, ultra: 1 }, 300), []);
  assert.equal(initialQualityGuess({ isFallbackAdapter: true }, ''), 'low');
  assert.equal(initialQualityGuess(null, 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)'), 'low');
  assert.equal(initialQualityGuess(null, 'Mozilla/5.0 (X11; Linux x86_64) Firefox/162.0'), 'medium');
});
