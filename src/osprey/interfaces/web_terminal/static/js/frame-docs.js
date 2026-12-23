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
 * A document is handed over once it is parsed, not at the frame's `load`: a
 * panel is shown and used while its images or a slow request still load, and
 * `load` waits for all of them. From a frame's insertion, and from its old
 * document's `pagehide`, the frame is looked at each animation frame until its
 * new document is parsed (at most FOLLOW_MS). `load` still hands it over too.
 *
 * A frame of another origin, or a sandboxed one (an opaque origin), cannot be
 * read and is skipped: it keeps its events to itself.
 *
 * A leaf: no imports, no import-time side effects.
 */

/** How long a frame is followed for its next document, in ms. */
const FOLLOW_MS = 15_000;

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
 * ones there now, and each one a frame shows later, as soon as it is parsed.
 * `onDoc` may be called more than once for a document.
 * @param {Document} host
 * @param {(doc: Document, frame: HTMLIFrameElement) => void} onDoc
 * @returns {() => void} stops watching (listeners `onDoc` added stay its own)
 */
export function watchFrameDocs(host, onDoc) {
  const view = host.defaultView;
  let stopped = false;
  /** @type {WeakSet<Document>} */
  const handed = new WeakSet();

  /**
   * Hand over `frame`'s document when it is parsed and new.
   * @param {HTMLIFrameElement} frame
   * @returns {boolean} whether the frame is settled: nothing more to wait for
   */
  const give = (frame) => {
    const doc = docOf(frame);
    if (!doc) return true;
    if (doc.readyState === 'loading') return false;
    if (!handed.has(doc)) {
      handed.add(doc);
      onDoc(doc, frame);
      // Its next document follows a navigation away from this one.
      doc.defaultView?.addEventListener('pagehide', () => follow(frame), { once: true });
    }
    // The empty document a frame starts with is not the one its src names.
    const placeholder =
      doc.URL === 'about:blank' && (frame.hasAttribute('src') || frame.hasAttribute('srcdoc'));
    return doc.readyState === 'complete' && !placeholder;
  };

  /** @param {HTMLIFrameElement} frame */
  const follow = (frame) => {
    const until = Date.now() + FOLLOW_MS;
    const tick = () => {
      if (stopped || !frame.isConnected || give(frame) || Date.now() > until) return;
      view?.requestAnimationFrame(tick);
    };
    tick();
  };

  /** @param {Event} event */
  const onLoad = (event) => {
    const target = /** @type {Element | null} */ (event.target);
    if (target?.tagName !== 'IFRAME') return;
    const frame = /** @type {HTMLIFrameElement} */ (target);
    const doc = docOf(frame);
    if (!doc) return;
    handed.add(doc);
    onDoc(doc, frame);
  };

  /** @param {ParentNode} root */
  const followAll = (root) =>
    root.querySelectorAll('iframe').forEach((f) => follow(/** @type {HTMLIFrameElement} */ (f)));

  const inserted = view
    ? new view.MutationObserver((records) => {
        for (const record of records)
          for (const node of record.addedNodes) {
            if (node.nodeType !== 1) continue;
            const el = /** @type {Element} */ (node);
            if (el.tagName === 'IFRAME') follow(/** @type {HTMLIFrameElement} */ (el));
            else followAll(el);
          }
      })
    : null;

  followAll(host);
  inserted?.observe(host, { childList: true, subtree: true });
  // `load` does not bubble, but a capture listener on the document sees it.
  host.addEventListener('load', onLoad, true);
  return () => {
    stopped = true;
    inserted?.disconnect();
    host.removeEventListener('load', onLoad, true);
  };
}
