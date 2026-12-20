import assert from 'node:assert/strict';
import { test } from 'node:test';
import { recoveryModes } from '../site/recovery.js';

test('music transforms show resume without a duplicate stage restart, including old failed jobs', () => {
  for (const kind of ['cover', 'mashup', 'repaint', 'vocal2bgm']) {
    const job = { kind, status: 'failed', failed_stage: 'Exporting', resume_stage: 'generated' };
    for (const can_restart_stage of [undefined, false, true]) {
      assert.deepEqual(recoveryModes({ ...job, can_restart_stage }), ['resume', 'retry']);
    }
  }
});
