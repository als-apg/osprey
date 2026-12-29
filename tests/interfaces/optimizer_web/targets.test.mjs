/** Unit tests for the control targets in the operator's words (targets.js). */

import { expect, test } from 'vitest';

import { TARGETS } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/targets.js';

test('every control target of the service has a label of its own and says where writes go', () => {
  expect(Object.keys(TARGETS)).toEqual(['va', 'standin', 'live']);
  const all = Object.values(TARGETS);
  expect(new Set(all.map((t) => t.label)).size).toBe(all.length);
  for (const { detail } of all) expect(detail).toMatch(/^Writes go to /);
});
