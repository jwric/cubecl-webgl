// Breaks a working browser on purpose, in ways no browser fails on demand.

const never = () => new Promise(() => {});
/** The WebGPU devices the module was given. */
const devices = [];

/** Replaces a method of `Class` with what `change` returns for the original. */
function replace(Class, method, change) {
  Class.prototype[method] = change(Class.prototype[method]);
}

function refuseWebGl() {
  for (const Canvas of [globalThis.HTMLCanvasElement, globalThis.OffscreenCanvas]) {
    if (!Canvas) continue;
    replace(Canvas, 'getContext', (getContext) => function (kind, ...rest) {
      return kind === 'webgl2' ? null : getContext.call(this, kind, ...rest);
    });
  }
}

/** Calls `change` with each device before the module gets it. */
function changeDevices(change) {
  replace(GPUAdapter, 'requestDevice', (requestDevice) => async function (...args) {
    const device = await requestDevice.apply(this, args);
    change(device);
    return device;
  });
}

const FAULTS = {
  'the adapter never comes': () => replace(GPU, 'requestAdapter', () => never),
  'no device': () => replace(GPUAdapter, 'requestDevice', () => () => Promise.reject(new DOMException('no more devices', 'OperationError'))),
  'the device is lost at once': () => changeDevices((device) => device.destroy()),
  'shaders are refused': () => replace(GPUDevice, 'createShaderModule', (createShaderModule) => function (description) {
    return createShaderModule.call(this, { ...description, code: `${description.code}\nthis is no shader` });
  }),
  'results are wrong': () => replace(GPUBuffer, 'getMappedRange', (getMappedRange) => function (...args) {
    const range = getMappedRange.apply(this, args);
    if (this.usage & GPUBufferUsage.MAP_READ) new Uint8Array(range)[4] ^= 1;
    return range;
  }),
  'reads never end': () => replace(GPUBuffer, 'mapAsync', () => never),
  'no WebGL2': refuseWebGl,
};

/** Applies the faults in `names`, which commas separate. */
export function sabotage(names) {
  if (globalThis.GPUAdapter) changeDevices((device) => devices.push(device));
  for (const name of names.split(',').filter(Boolean)) FAULTS[name]();
}

/** Destroys the last WebGPU device, which looks like a loss to the module. */
export const loseDevice = () => devices.at(-1).destroy();
