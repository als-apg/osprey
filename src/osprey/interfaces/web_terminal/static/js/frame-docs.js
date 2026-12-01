// @ts-check
/* OSPREY Web Terminal — the documents of a window's panel frames
 *
 * A panel is an iframe, so a key pressed or a button clicked inside it is an
 * event of the panel's own document and never reaches the window that holds
 * the frame. A module that wants to hear such events calls {@link watchFrameDocs}
 * with the holding document: it is handed the document of every frame on this
 * origin, now and again after each navigation (a navigation replaces the
 * frame's document, and with it every listener on the old one).
 *
 * A frame of another origin, or a sandboxed one (an opaque origin), cannot be
 * read and is skipped: it keeps its events to itself.
 *
 * A leaf: no imports, no import-time side effects.
 */

/**
 * The document of `frame`, or null when it is not ours to read.
 * @param {HTMLIFrameElement} frame
 * @returns {Document | null}
 */
function docOf(frame) {
  try {
    return frame.contentDocument;
  } catch {
    return null;
  }
}

/**
 * Call `onDoc` with the document of every same-origin iframe in `host`: the
 * ones there now, and each one a frame loads later.
 * @param {Document} host
 * @param {(doc: Document, frame: HTMLIFrameElement) => void} onDoc
 * @returns {() => void} stops watching (listeners `onDoc` added stay its own)
 */
export function watchFrameDocs(host, onDoc) {
  /** @param {Element} frame */
  const visit = (frame) => {
    const doc = docOf(/** @type {HTMLIFrameElement} */ (frame));
    if (doc) onDoc(doc, /** @type {HTMLIFrameElement} */ (frame));
  };

  /** @param {Event} event */
  const onLoad = (event) => {
    const target = /** @type {Element | null} */ (event.target);
    if (target?.tagName === 'IFRAME') visit(target);
  };

  host.querySelectorAll('iframe').forEach(visit);
  // `load` does not bubble, but a capture listener on the document sees it.
  host.addEventListener('load', onLoad, true);
  return () => host.removeEventListener('load', onLoad, true);
}
