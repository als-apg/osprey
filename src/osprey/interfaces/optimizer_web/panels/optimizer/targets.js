// @ts-check
/**
 * Every `ControlTarget`, in the operator's words. The service names the
 * target of a draft; the panel never picks one by default.
 *
 * @module targets
 */

export const TARGETS = Object.freeze({
  va: {
    label: 'Virtual',
    icon: 'monitor',
    tone: '',
    detail: 'Writes go to the virtual accelerator, not to the machine.',
  },
  standin: {
    label: 'Rehearsal',
    icon: 'layers',
    tone: 'info',
    detail: 'Writes go to the rehearsal stand-in, not to the machine.',
  },
  live: {
    label: 'Live',
    icon: 'radiation',
    tone: 'err',
    detail: 'Writes go to the accelerator itself.',
  },
});
