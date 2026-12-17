import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildBlenderCliCommand,
  buildInstallCommand,
  buildSolverPlan,
  computeStepsPerFrame,
  EXTENSION_FILES,
  shellQuote,
} from './nedoConfig';

test('computeStepsPerFrame matches NeDO 300 Hz training timestep', () => {
  assert.equal(computeStepsPerFrame(30), 10);
  assert.equal(computeStepsPerFrame(24), 12);
  assert.equal(computeStepsPerFrame(60), 5);
  assert.throws(() => computeStepsPerFrame(0));
});

test('buildInstallCommand formats Linux flags and quotes paths safely', () => {
  assert.equal(
    buildInstallCommand({
      targetDir: '~/nedo',
      cudaTrack: 'auto',
      installBlender: false,
      blenderBin: 'blender',
    }),
    './install_nedo.sh'
  );

  assert.equal(
    buildInstallCommand({
      targetDir: '/data/my nedo',
      cudaTrack: 'cu126',
      installBlender: true,
      blenderBin: '/opt/blender-5.3/blender',
    }),
    "./install_nedo.sh --target '/data/my nedo' --cuda cu126 --install-blender /opt/blender-5.3/blender"
  );
});

test('buildBlenderCliCommand targets Blender 5.2/5.3 extension zip', () => {
  assert.equal(
    buildBlenderCliCommand('blender'),
    'blender --command extension install-file -r user_default --enable nedo_cloth_bridge-0.3.0.zip'
  );
  assert.equal(shellQuote('simple/path'), 'simple/path');
});

test('buildSolverPlan calculates dt, settle frames, and optional attachment stiffness', () => {
  const withPins = buildSolverPlan({
    preset: 'SILK',
    fps: 24,
    frameCount: 120,
    iterations: 15,
    settleSeconds: 1.0,
    usePins: true,
    pinStiffness: 1250,
    nedoDir: '/home/user/nedo/',
  });

  assert.equal(withPins.stepsPerFrame, 12);
  assert.equal(withPins.settleFrames, 24);
  assert.equal(withPins.totalSteps, (120 + 24) * 12);
  assert.equal(withPins.planObject.attachment_stiffness, 1250);
  assert.equal(withPins.planObject.base_config, '/home/user/nedo/config.yaml');

  const noPins = buildSolverPlan({
    preset: 'COTTON',
    fps: 30,
    frameCount: 150,
    iterations: 10,
    settleSeconds: 0,
    usePins: false,
    pinStiffness: 1000,
    nedoDir: '~/nedo',
  });
  assert.equal('attachment_stiffness' in noPins.planObject, false);
  assert.ok(EXTENSION_FILES.some((f) => f.id === 'manifest'));
});
