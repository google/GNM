(function () {
  'use strict';

  const CLIP_IDS = ['expr_07', 'expr_17', 'expr_14', 'expr_08'];
  const AVATAR_IDS = ['1', '2', '3', '4'];

  const MOD_LABELS = {
    full_mesh_overlay: 'Overlay',
    landmarks_vit_large: 'Facial Landmarks',
  };

  const EXPR_07_POSTERS = {
    input: './assets/posters/pipe_input_poster.jpg',
    landmarks_vit_large: './assets/posters/pipe_lmk_poster.jpg',
    full_mesh_overlay: './assets/posters/pipe_mesh_poster.jpg',
    landmarks_edge_xxs: './assets/posters/model_edge_poster.jpg',
    gmr: './assets/posters/model_gmr_poster.jpg',
  };

  const MAX_BLOB_CACHE_BYTES = 128 * 1024 * 1024;
  const NEAR_ROOT_MARGIN = '200px 0px';
  const PLAY_THRESHOLDS = [0, 0.05, 0.15, 0.3];
  const SCROLL_LOAD_DEBOUNCE_MS = 180;
  const PRELOAD_IDLE_DELAY_MS = 400;
  const STATUS_SHOW_DELAY_MS = 120;
  const SYNC_INTERVAL_MS = 150;
  const SYNC_HARD_SEEK_SEC = 0.1;
  const SYNC_NUDGE_SEC = 0.02;

  const imageBlobs = new Map();
  const imageInflight = new Map();
  const posterSeqs = new WeakMap();

  function requireElement(id) {
    const el = document.getElementById(id);
    if (!el) throw new Error(`Missing required element: #${id}`);
    return el;
  }

  function getModLabel(mod) {
    const label = MOD_LABELS[mod];
    if (!label) throw new Error(`Unknown pipeline modality: ${mod}`);
    return label;
  }

  function getClipPoster(clip, kind) {
    if (!CLIP_IDS.includes(clip)) throw new Error(`Unknown clip: ${clip}`);
    if (!Object.prototype.hasOwnProperty.call(EXPR_07_POSTERS, kind)) {
      throw new Error(`Unknown clip poster kind: ${kind}`);
    }
    if (clip === 'expr_07') return EXPR_07_POSTERS[kind];
    return `./assets/posters/${clip}_${kind}_poster.jpg`;
  }

  function getAvatarPoster(clip, avatar) {
    if (!CLIP_IDS.includes(clip)) throw new Error(`Unknown clip: ${clip}`);
    if (!AVATAR_IDS.includes(avatar)) throw new Error(`Unknown avatar: ${avatar}`);
    if (clip === 'expr_07' && avatar === '1') {
      return './assets/posters/avatar_default_poster.jpg';
    }
    return `./assets/posters/${clip}_avatar${avatar}_poster.jpg`;
  }

  /**
   * Fetches an image into an in-memory Blob URL once per session. Static hosts
   * without Cache-Control headers otherwise re-fetch on <video poster> and
   * <img> swaps, flashing blank between clips.
   */
  function loadImageBlob(url, priority = 'low') {
    const cached = imageBlobs.get(url);
    if (cached) return Promise.resolve(cached);
    const pending = imageInflight.get(url);
    if (pending) return pending;

    const promise = fetch(url, { credentials: 'same-origin', priority })
      .then((resp) => {
        if (!resp.ok) throw new Error(`Failed to fetch image ${url}: HTTP ${resp.status}`);
        return resp.blob();
      })
      .then((blob) => {
        const blobUrl = URL.createObjectURL(blob);
        imageBlobs.set(url, blobUrl);
        imageInflight.delete(url);
        return blobUrl;
      })
      .catch((err) => {
        imageInflight.delete(url);
        throw err;
      });
    imageInflight.set(url, promise);
    return promise;
  }

  function preloadImages(urls) {
    urls.forEach((url) => {
      if (imageBlobs.has(url) || imageInflight.has(url)) return;
      loadImageBlob(url, 'low').catch(() => {});
    });
  }

  function clearVideoPoster(video) {
    posterSeqs.set(video, (posterSeqs.get(video) || 0) + 1);
    delete video.dataset.posterUrl;
    video.removeAttribute('poster');
  }

  function setVideoPoster(video, posterUrl) {
    const seq = (posterSeqs.get(video) || 0) + 1;
    posterSeqs.set(video, seq);
    video.dataset.posterUrl = posterUrl;

    const current = video.getAttribute('poster');
    if (current === posterUrl) return;

    const cached = imageBlobs.get(posterUrl);
    if (cached) {
      if (current !== cached) {
        video.removeAttribute('poster');
        video.setAttribute('poster', cached);
      }
      return;
    }

    // Clear the previous clip's poster immediately so it can never flash while
    // the new poster is still downloading.
    video.removeAttribute('poster');
    loadImageBlob(posterUrl, 'high')
      .then((blobUrl) => {
        if (posterSeqs.get(video) !== seq || video.dataset.posterUrl !== posterUrl) return;
        video.setAttribute('poster', blobUrl);
      })
      .catch((err) => {
        console.error('Failed to load poster:', posterUrl, err);
      });
  }

  function setActivePill(group, activeBtn) {
    group.querySelectorAll('.pred-pill').forEach((btn) => {
      const isActive = btn === activeBtn;
      btn.classList.toggle('is-active', isActive);
      if (btn.getAttribute('role') === 'tab') {
        btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
      }
    });
  }

  function syncPlayButtons(buttons, isPaused) {
    const label = isPaused ? 'Play video' : 'Pause video';
    const title = isPaused ? 'Play' : 'Pause';
    buttons.forEach((btn) => {
      btn.classList.toggle('is-paused', isPaused);
      btn.setAttribute('aria-label', label);
      btn.title = title;
    });
  }

  function makeAbortError() {
    return new DOMException('Operation aborted', 'AbortError');
  }

  function isAbortError(err) {
    return Boolean(err && err.name === 'AbortError');
  }

  function clampTime(time, duration) {
    if (!Number.isFinite(time) || time <= 0) return 0;
    if (!Number.isFinite(duration) || duration <= 0) return 0;
    return Math.min(time, Math.max(0, duration - 0.001));
  }

  function wrappedTimeDiff(followerTime, masterTime, duration) {
    let diff = followerTime - masterTime;
    if (Number.isFinite(duration) && duration > 0) {
      if (diff > duration / 2) diff -= duration;
      else if (diff < -duration / 2) diff += duration;
    }
    return diff;
  }

  function isEntryInPlayView(entry) {
    if (!entry.isIntersecting) return false;
    return entry.intersectionRatio >= 0.15 || entry.intersectionRect.height >= 120;
  }

  function formatLoadingLabel(loaded, total, allTotalsKnown) {
    if (allTotalsKnown && total > 0) {
      const pct = Math.min(99, Math.floor((loaded / total) * 100));
      return `Loading ${pct}%`;
    }
    return 'Loading…';
  }

  /**
   * Creates a subtle top-left loading/error pill inside a positioned video stage.
   * Showing a loading state is briefly delayed so cached switches do not flicker.
   */
  function createStatusBadge(container, onRetry) {
    const el = document.createElement('div');
    el.className = 'pred-video-status';
    el.setAttribute('role', 'status');
    el.setAttribute('aria-live', 'off');

    const spinner = document.createElement('span');
    spinner.className = 'pred-video-spinner';
    spinner.setAttribute('aria-hidden', 'true');

    const textEl = document.createElement('span');
    textEl.className = 'pred-video-status-text';

    const retryBtn = document.createElement('button');
    retryBtn.type = 'button';
    retryBtn.className = 'pred-video-retry-btn';
    retryBtn.textContent = 'Retry';
    retryBtn.hidden = true;
    retryBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      onRetry();
    });

    el.append(spinner, textEl, retryBtn);
    container.appendChild(el);

    let showTimer = null;
    let visible = false;
    let lastText = '';

    function clearTimer() {
      if (showTimer !== null) {
        clearTimeout(showTimer);
        showTimer = null;
      }
    }

    function setText(text) {
      if (text !== lastText) {
        lastText = text;
        textEl.textContent = text;
      }
    }

    return {
      showLoading(text, delayMs = STATUS_SHOW_DELAY_MS) {
        el.classList.remove('is-error');
        el.setAttribute('aria-live', 'off');
        retryBtn.hidden = true;
        setText(text);
        if (visible) return;
        if (delayMs <= 0) {
          clearTimer();
          visible = true;
          el.classList.add('is-visible');
          return;
        }
        if (showTimer !== null) return;
        showTimer = setTimeout(() => {
          showTimer = null;
          visible = true;
          el.classList.add('is-visible');
        }, delayMs);
      },
      showError(text) {
        clearTimer();
        setText(text);
        retryBtn.hidden = false;
        el.setAttribute('aria-live', 'polite');
        el.classList.add('is-error', 'is-visible');
        visible = true;
      },
      hide() {
        clearTimer();
        if (!visible && !el.classList.contains('is-error')) return;
        visible = false;
        el.classList.remove('is-visible', 'is-error');
        retryBtn.hidden = true;
      },
    };
  }

  /**
   * Reference-counted LRU cache of fully fetched MP4 Blob URLs with in-flight
   * deduplication, subscriber-scoped cancellation, and byte-progress callbacks.
   *
   * Loading synced clips into Blob URLs ensures every clip is 100% buffered
   * before playback starts, stays cleanly seekable even when the host answers
   * Range requests with HTTP 200, and avoids duplicate downloads across views.
   */
  function createVideoBlobCache(maxBytes) {
    const cache = new Map();
    const inflight = new Map();
    let totalBytes = 0;

    function evict() {
      if (totalBytes <= maxBytes) return;
      for (const [url, entry] of cache.entries()) {
        if (totalBytes <= maxBytes) break;
        if (entry.refs > 0) continue;
        cache.delete(url);
        totalBytes -= entry.size;
        URL.revokeObjectURL(entry.blobUrl);
      }
    }

    function makeLease(url, entry) {
      entry.refs += 1;
      let released = false;
      return {
        url,
        blobUrl: entry.blobUrl,
        size: entry.size,
        release() {
          if (released) return;
          released = true;
          entry.refs -= 1;
          if (entry.refs === 0) evict();
        },
      };
    }

    async function runFetch(url, job) {
      try {
        const resp = await fetch(url, {
          credentials: 'same-origin',
          signal: job.controller.signal,
        });
        if (!resp.ok) {
          throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
        }
        const rawLen = Number(resp.headers.get('content-length'));
        const hasEncoding = Boolean(resp.headers.get('content-encoding'));
        if (!hasEncoding && Number.isFinite(rawLen) && rawLen > 0) {
          job.total = rawLen;
          job.subscribers.forEach((sub) => sub.onProgress?.(0, job.total));
        }

        if (!resp.body) {
          throw new Error(`Missing response body stream for ${url}`);
        }
        const reader = resp.body.getReader();
        const chunks = [];
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          job.loaded += value.byteLength;
          if (job.total > 0 && job.loaded > job.total) job.total = job.loaded;
          job.subscribers.forEach((sub) => sub.onProgress?.(job.loaded, job.total));
        }
        const blob = new Blob(chunks, { type: 'video/mp4' });

        if (inflight.get(url) === job) inflight.delete(url);
        if (job.subscribers.size === 0) return;

        const blobUrl = URL.createObjectURL(blob);
        const entry = { blobUrl, size: blob.size, refs: 0 };
        cache.set(url, entry);
        totalBytes += blob.size;

        const subs = Array.from(job.subscribers);
        job.subscribers.clear();
        subs.forEach((sub) => {
          sub.cleanup();
          sub.onProgress?.(entry.size, entry.size);
          sub.resolve(makeLease(url, entry));
        });
        evict();
      } catch (err) {
        if (inflight.get(url) === job) inflight.delete(url);
        const subs = Array.from(job.subscribers);
        job.subscribers.clear();
        subs.forEach((sub) => {
          sub.cleanup();
          sub.reject(err);
        });
      }
    }

    return {
      has(url) {
        return cache.has(url);
      },
      acquire(url, { signal, onProgress } = {}) {
        if (signal && signal.aborted) {
          return Promise.reject(makeAbortError());
        }
        const existing = cache.get(url);
        if (existing) {
          cache.delete(url);
          cache.set(url, existing);
          onProgress?.(existing.size, existing.size);
          return Promise.resolve(makeLease(url, existing));
        }

        let job = inflight.get(url);
        let isNew = false;
        if (!job) {
          job = {
            controller: new AbortController(),
            subscribers: new Set(),
            loaded: 0,
            total: 0,
          };
          inflight.set(url, job);
          isNew = true;
        }

        return new Promise((resolve, reject) => {
          const onAbort = () => {
            if (!job.subscribers.delete(sub)) return;
            if (job.subscribers.size === 0) {
              if (inflight.get(url) === job) inflight.delete(url);
              job.controller.abort();
            }
            reject(makeAbortError());
          };
          const sub = {
            resolve,
            reject,
            onProgress,
            cleanup() {
              if (signal) signal.removeEventListener('abort', onAbort);
            },
          };
          job.subscribers.add(sub);
          if (signal) signal.addEventListener('abort', onAbort, { once: true });
          if (isNew) {
            runFetch(url, job);
          } else if (job.loaded > 0 || job.total > 0) {
            onProgress?.(job.loaded, job.total);
          }
        });
      },
    };
  }

  /**
   * Waits until a paused video can play through and, when requested, has seeked
   * to targetTime. Leaves currentTime and poster untouched when holding on the
   * initial preview (targetTime === 0 && !showDecodedFrame) so the poster stays
   * visible until every video in a synced group starts together.
   */
  function waitForVideoReady(video, { targetTime = 0, showDecodedFrame = false, signal } = {}) {
    if (signal && signal.aborted) return Promise.reject(makeAbortError());

    return new Promise((resolve, reject) => {
      let seekIssued = false;
      let settled = false;

      function cleanup() {
        video.removeEventListener('loadedmetadata', check);
        video.removeEventListener('loadeddata', check);
        video.removeEventListener('canplay', check);
        video.removeEventListener('canplaythrough', check);
        video.removeEventListener('seeked', check);
        video.removeEventListener('error', onError);
        if (signal) signal.removeEventListener('abort', onAbort);
      }

      function finish() {
        if (settled) return;
        settled = true;
        cleanup();
        resolve();
      }

      function fail(err) {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      }

      function onAbort() {
        fail(makeAbortError());
      }

      function onError() {
        const code = video.error ? video.error.code : 'unknown';
        fail(new Error(`Video decode error on #${video.id} (code ${code})`));
      }

      function check() {
        if (settled) return;
        if (video.error) {
          onError();
          return;
        }
        if (video.readyState < HTMLMediaElement.HAVE_METADATA) return;

        const clamped = clampTime(targetTime, video.duration);
        const needsSeek = Math.abs(video.currentTime - clamped) > 0.005;
        if (!seekIssued && needsSeek) {
          seekIssued = true;
          video.currentTime = clamped;
          return;
        }
        if (video.seeking) return;

        const minReady = seekIssued || showDecodedFrame
          ? HTMLMediaElement.HAVE_FUTURE_DATA
          : HTMLMediaElement.HAVE_ENOUGH_DATA;
        if (video.readyState < minReady) return;

        if (showDecodedFrame) {
          clearVideoPoster(video);
        }
        finish();
      }

      video.addEventListener('loadedmetadata', check);
      video.addEventListener('loadeddata', check);
      video.addEventListener('canplay', check);
      video.addEventListener('canplaythrough', check);
      video.addEventListener('seeked', check);
      video.addEventListener('error', onError);
      if (signal) signal.addEventListener('abort', onAbort, { once: true });

      check();
    });
  }

  function observeVisibility(target, { onNearChange, onViewChange }) {
    if (!('IntersectionObserver' in window)) {
      onNearChange(true);
      onViewChange(true);
      return;
    }
    const nearIo = new IntersectionObserver(
      (entries) => {
        const latest = entries[entries.length - 1];
        onNearChange(latest.isIntersecting);
      },
      { rootMargin: NEAR_ROOT_MARGIN, threshold: 0 }
    );
    const playIo = new IntersectionObserver(
      (entries) => {
        const latest = entries[entries.length - 1];
        onViewChange(isEntryInPlayView(latest));
      },
      { threshold: PLAY_THRESHOLDS }
    );
    nearIo.observe(target);
    playIo.observe(target);
  }

  const blobCache = createVideoBlobCache(MAX_BLOB_CACHE_BYTES);

  // Keeps off-screen near-viewport preloads from competing with a visible
  // section that is actively downloading its videos.
  let activeForegroundLoads = 0;
  const idlePreloadWaiters = new Set();

  function beginForegroundLoad() {
    activeForegroundLoads += 1;
    let ended = false;
    return () => {
      if (ended) return;
      ended = true;
      activeForegroundLoads -= 1;
      if (activeForegroundLoads === 0 && idlePreloadWaiters.size > 0) {
        const waiters = Array.from(idlePreloadWaiters);
        idlePreloadWaiters.clear();
        waiters.forEach((fn) => fn());
      }
    };
  }

  /**
   * Coordinates a group of videos (split-wipe, 3-up, side-by-side, or 3-card
   * model showcase) so all active videos stay stopped on matched preview
   * posters until every clip is fully loaded, then start and stay in lockstep.
   */
  function createSyncedVideoGroup({
    observeEl,
    allVideos,
    stageEls = [],
    perVideoBadges = false,
    nativeControls = false,
    onPauseChange = () => {},
    onNearView,
  }) {
    const leases = new Map();
    const stageBadges = new Map();
    const videoBadges = new Map();
    const pauseIgnoreCounts = new WeakMap();

    let activeSpecs = [];
    let activeStage = null;
    let currentProgress = [];
    let userPaused = false;
    let forcePlay = false;
    let inView = false;
    let nearView = false;
    let nearNotified = false;
    let phase = 'idle'; // 'idle' | 'loading' | 'ready' | 'playing' | 'buffering' | 'error'
    let hasShownFrame = false;
    let pendingTime = 0;
    let pendingSeekDisplay = false;
    let loadSeq = 0;
    let abortController = null;
    let loadDebounceTimer = null;
    let idleWaiter = null;
    let endForeground = null;
    let syncTimer = null;

    function retry() {
      if (phase !== 'error') return;
      startLoading(++loadSeq);
    }

    if (perVideoBadges) {
      allVideos.forEach((video) => {
        videoBadges.set(video, createStatusBadge(video.parentElement, retry));
      });
    } else {
      stageEls.forEach((stage) => {
        stageBadges.set(stage, createStatusBadge(stage, retry));
      });
    }

    // Strip declarative src before any load can occur so playback goes strictly
    // through the deduplicated Blob cache while keeping the HTML poster intact.
    allVideos.forEach((video) => {
      video.autoplay = false;
      video.muted = true;
      video.defaultMuted = true;
      video.playsInline = true;
      video.loop = true;
      video.preload = 'none';
      if (video.hasAttribute('src')) {
        video.removeAttribute('src');
        if (video.networkState !== HTMLMediaElement.NETWORK_EMPTY) {
          video.load();
        }
      }
      video.addEventListener('waiting', () => {
        if (phase !== 'playing' || activeSpecs.length < 2) return;
        if (!activeSpecs.some((s) => s.video === video)) return;
        if (video.seeking || video.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) return;
        handleMidPlaybackStall();
      });
      if (nativeControls) {
        video.addEventListener('pause', () => {
          const pending = pauseIgnoreCounts.get(video) || 0;
          if (pending > 0) {
            pauseIgnoreCounts.set(video, pending - 1);
            return;
          }
          if (phase !== 'playing' || document.hidden || !inView) return;
          userPaused = true;
          forcePlay = false;
          phase = 'ready';
          if (Number.isFinite(video.currentTime)) {
            pendingTime = video.currentTime;
            pendingSeekDisplay = true;
          }
          onPauseChange(true);
        });
        video.addEventListener('play', () => {
          userPaused = false;
          if (phase === 'ready') {
            phase = 'playing';
            hasShownFrame = true;
            pendingSeekDisplay = true;
          }
          onPauseChange(false);
        });
        video.addEventListener('playing', () => {
          if (!video.paused) pauseIgnoreCounts.set(video, 0);
        });
      }
    });

    function hideAllBadges() {
      stageBadges.forEach((b) => b.hide());
      videoBadges.forEach((b) => b.hide());
    }

    function updateLoadingBadges(progressByIdx) {
      if (perVideoBadges) {
        activeSpecs.forEach((spec, idx) => {
          const badge = videoBadges.get(spec.video);
          if (!badge) return;
          const p = progressByIdx[idx];
          if (p.done) {
            badge.showLoading('Syncing…');
          } else {
            badge.showLoading(formatLoadingLabel(p.loaded, p.total, p.total > 0));
          }
        });
        return;
      }
      const badge = activeStage ? stageBadges.get(activeStage) : null;
      if (!badge) return;
      let loaded = 0;
      let total = 0;
      let allKnown = progressByIdx.length > 0;
      let allDone = true;
      progressByIdx.forEach((p) => {
        if (!p.done) allDone = false;
        if (p.total > 0) {
          loaded += p.loaded;
          total += p.total;
        } else {
          allKnown = false;
        }
      });
      const doneLabel = activeSpecs.length > 1 ? 'Syncing…' : 'Loading…';
      badge.showLoading(allDone ? doneLabel : formatLoadingLabel(loaded, total, allKnown));
    }

    function showErrorBadge(message) {
      hideAllBadges();
      if (perVideoBadges) {
        const first = activeSpecs[0];
        if (first) videoBadges.get(first.video)?.showError(message);
        return;
      }
      if (activeStage) stageBadges.get(activeStage)?.showError(message);
    }

    function clearDebounce() {
      if (loadDebounceTimer !== null) {
        clearTimeout(loadDebounceTimer);
        loadDebounceTimer = null;
      }
      if (idleWaiter !== null) {
        idlePreloadWaiters.delete(idleWaiter);
        idleWaiter = null;
      }
    }

    function stopSyncLoop() {
      if (syncTimer !== null) {
        clearInterval(syncTimer);
        syncTimer = null;
      }
    }

    function releaseForeground() {
      if (endForeground) {
        const fn = endForeground;
        endForeground = null;
        fn();
      }
    }

    function cancelInflight() {
      clearDebounce();
      if (abortController) {
        const ac = abortController;
        abortController = null;
        ac.abort();
      }
      releaseForeground();
    }

    function pauseOne(video) {
      if (video.paused) return;
      if (nativeControls) {
        pauseIgnoreCounts.set(video, (pauseIgnoreCounts.get(video) || 0) + 1);
      }
      video.pause();
    }

    function pauseAll() {
      allVideos.forEach((v) => {
        v.autoplay = false;
        if (v.playbackRate !== 1) v.playbackRate = 1;
        pauseOne(v);
      });
    }

    function detachVideo(video, posterUrl) {
      const lease = leases.get(video);
      if (lease) {
        leases.delete(video);
      }
      video.autoplay = false;
      pauseOne(video);
      if (posterUrl) setVideoPoster(video, posterUrl);
      const hadSrc = video.hasAttribute('src');
      video.preload = 'none';
      if (hadSrc) {
        video.removeAttribute('src');
        video.load();
      }
      if (lease) lease.release();
    }

    function attachLease(video, lease, { clearPosterBeforeLoad }) {
      const prev = leases.get(video);
      if (prev && prev.url === lease.url && video.getAttribute('src') === prev.blobUrl) {
        lease.release();
        return;
      }
      leases.set(video, lease);
      video.autoplay = false;
      video.muted = true;
      video.defaultMuted = true;
      video.playsInline = true;
      video.loop = true;
      video.preload = 'auto';
      if (clearPosterBeforeLoad) {
        clearVideoPoster(video);
      }
      video.src = lease.blobUrl;
      video.load();
      if (prev) prev.release();
    }

    function shouldPlay() {
      return (inView || forcePlay) && !userPaused && !document.hidden;
    }

    function allActiveCached() {
      return activeSpecs.every((spec) => {
        const lease = leases.get(spec.video);
        return (lease && lease.url === spec.url) || blobCache.has(spec.url);
      });
    }

    function scheduleLoad(seq, delayMs) {
      clearDebounce();
      if (delayMs <= 0 || allActiveCached()) {
        startLoading(seq);
        return;
      }
      loadDebounceTimer = setTimeout(() => {
        loadDebounceTimer = null;
        if (seq !== loadSeq) return;
        if (!nearView && !inView) return;
        if (!inView && activeForegroundLoads > 0) {
          idleWaiter = () => {
            idleWaiter = null;
            if (seq === loadSeq && (nearView || inView) && phase === 'idle') {
              scheduleLoad(seq, inView ? 0 : PRELOAD_IDLE_DELAY_MS);
            }
          };
          idlePreloadWaiters.add(idleWaiter);
          return;
        }
        startLoading(seq);
      }, delayMs);
    }

    async function startLoading(seq) {
      cancelInflight();
      stopSyncLoop();
      phase = 'loading';
      if (inView || forcePlay) endForeground = beginForegroundLoad();

      const ac = new AbortController();
      abortController = ac;
      const specs = activeSpecs.slice();
      const progress = specs.map((spec) => {
        const existing = leases.get(spec.video);
        if (existing && existing.url === spec.url) {
          return { loaded: existing.size, total: existing.size, done: true };
        }
        return { loaded: 0, total: 0, done: false };
      });
      currentProgress = progress;
      if (inView || forcePlay) updateLoadingBadges(progress);

      const newlyAcquired = [];
      try {
        const specLeases = await Promise.all(
          specs.map((spec, idx) => {
            const existing = leases.get(spec.video);
            if (existing && existing.url === spec.url && spec.video.getAttribute('src') === existing.blobUrl) {
              return Promise.resolve(null);
            }
            return blobCache
              .acquire(spec.url, {
                signal: ac.signal,
                onProgress(loaded, total) {
                  if (seq !== loadSeq) return;
                  progress[idx].loaded = loaded;
                  progress[idx].total = total;
                  if (inView || forcePlay) updateLoadingBadges(progress);
                },
              })
              .then((lease) => {
                if (ac.signal.aborted || seq !== loadSeq) {
                  lease.release();
                  throw makeAbortError();
                }
                newlyAcquired.push(lease);
                progress[idx].loaded = lease.size;
                progress[idx].total = lease.size;
                progress[idx].done = true;
                if (inView || forcePlay) updateLoadingBadges(progress);
                return lease;
              });
          })
        );

        if (seq !== loadSeq || ac.signal.aborted) {
          newlyAcquired.forEach((l) => l.release());
          return;
        }

        // Attach all blobs together once every clip in the group is in memory,
        // so one side never drops its preview poster while a sibling downloads.
        specs.forEach((spec, idx) => {
          const lease = specLeases[idx];
          if (!lease) return;
          attachLease(spec.video, lease, {
            clearPosterBeforeLoad: Boolean(spec.clearPosterOnAttach),
          });
        });
        newlyAcquired.length = 0;

        await Promise.all(
          specs.map((spec) =>
            waitForVideoReady(spec.video, {
              targetTime: pendingTime,
              showDecodedFrame: pendingSeekDisplay,
              signal: ac.signal,
            })
          )
        );

        if (seq !== loadSeq || ac.signal.aborted) return;
        if (abortController === ac) abortController = null;
        releaseForeground();
        if (pendingSeekDisplay) hasShownFrame = true;
        phase = 'ready';
        hideAllBadges();

        if (shouldPlay()) {
          playAllSynced(seq);
        }
      } catch (err) {
        const wasAborted = ac.signal.aborted;
        // Abort any still-running sibling fetches so they cannot leak leases later.
        ac.abort();
        newlyAcquired.forEach((l) => l.release());
        if (abortController === ac) abortController = null;
        if (seq === loadSeq) releaseForeground();
        if (seq !== loadSeq || wasAborted || isAbortError(err)) return;
        phase = 'error';
        console.error('Failed to load synced video group:', err);
        showErrorBadge('Failed to load video');
      }
    }

    async function handleMidPlaybackStall() {
      const seq = ++loadSeq;
      stopSyncLoop();
      const vids = activeSpecs.map((s) => s.video);
      const master = vids[0];
      const anchorTime = master && Number.isFinite(master.currentTime) ? master.currentTime : 0;
      pauseAll();
      phase = 'buffering';
      pendingTime = anchorTime;
      pendingSeekDisplay = true;

      const ac = new AbortController();
      abortController = ac;
      if (inView) {
        updateLoadingBadges(activeSpecs.map(() => ({ loaded: 1, total: 1, done: true })));
      }
      try {
        await Promise.all(
          vids.map((v) =>
            waitForVideoReady(v, {
              targetTime: anchorTime,
              showDecodedFrame: true,
              signal: ac.signal,
            })
          )
        );
        if (seq !== loadSeq || ac.signal.aborted) return;
        if (abortController === ac) abortController = null;
        phase = 'ready';
        hideAllBadges();
        if (shouldPlay()) playAllSynced(seq);
      } catch (err) {
        if (seq !== loadSeq || isAbortError(err)) return;
        if (abortController === ac) abortController = null;
        phase = 'error';
        console.error('Synced video group stalled with error:', err);
        showErrorBadge('Playback error');
      }
    }

    function startSyncLoop() {
      stopSyncLoop();
      if (activeSpecs.length < 2) return;
      syncTimer = setInterval(() => {
        if (phase !== 'playing') return;
        if (!shouldPlay()) return;
        const vids = activeSpecs.map((s) => s.video);
        const master = vids[0];
        if (!master) return;

        if (vids.some((v) => !v.seeking && v.readyState < HTMLMediaElement.HAVE_FUTURE_DATA)) {
          handleMidPlaybackStall();
          return;
        }
        if (master.seeking) return;
        if (master.paused) {
          playAllSynced(loadSeq);
          return;
        }

        const dur = master.duration;
        for (let i = 1; i < vids.length; i++) {
          const follower = vids[i];
          if (follower.seeking) continue;
          if (follower.paused) {
            const p = follower.play();
            if (p && typeof p.catch === 'function') {
              p.catch((err) => {
                if (isAbortError(err)) return;
                if (err && err.name === 'NotAllowedError') {
                  stopSyncLoop();
                  pauseAll();
                  phase = 'ready';
                  userPaused = true;
                  onPauseChange(true);
                }
              });
            }
          }
          const diff = wrappedTimeDiff(follower.currentTime, master.currentTime, dur);
          const absDiff = Math.abs(diff);
          if (absDiff > SYNC_HARD_SEEK_SEC) {
            follower.playbackRate = 1;
            follower.currentTime = clampTime(master.currentTime, follower.duration);
          } else if (absDiff > SYNC_NUDGE_SEC) {
            follower.playbackRate = diff > 0 ? 0.94 : 1.06;
          } else if (follower.playbackRate !== 1) {
            follower.playbackRate = 1;
          }
        }
      }, SYNC_INTERVAL_MS);
    }

    async function playAllSynced(seq = loadSeq) {
      if (seq !== loadSeq || !shouldPlay()) return;
      const vids = activeSpecs.map((s) => s.video);
      if (vids.length === 0) return;

      const master = vids[0];
      const anchorTime = hasShownFrame && Number.isFinite(master.currentTime)
        ? master.currentTime
        : pendingTime;
      const needsAlign = vids.some(
        (v) =>
          v.seeking ||
          v.readyState < HTMLMediaElement.HAVE_FUTURE_DATA ||
          Math.abs(wrappedTimeDiff(v.currentTime, anchorTime, master.duration)) > SYNC_NUDGE_SEC
      );

      if (needsAlign) {
        const ac = new AbortController();
        abortController = ac;
        try {
          await Promise.all(
            vids.map((v) =>
              waitForVideoReady(v, {
                targetTime: anchorTime,
                showDecodedFrame: hasShownFrame || anchorTime > 0,
                signal: ac.signal,
              })
            )
          );
        } catch (err) {
          if (abortController === ac) abortController = null;
          if (seq !== loadSeq || isAbortError(err)) return;
          phase = 'error';
          console.error('Failed to align synced videos:', err);
          showErrorBadge('Playback error');
          return;
        }
        if (abortController === ac) abortController = null;
        if (seq !== loadSeq || !shouldPlay()) {
          return;
        }
      }

      vids.forEach((v) => {
        v.playbackRate = 1;
        v.muted = true;
      });
      phase = 'playing';
      hasShownFrame = true;
      pendingSeekDisplay = true;
      hideAllBadges();

      let blocked = false;
      vids.forEach((v) => {
        const p = v.play();
        if (p && typeof p.catch === 'function') {
          p.catch((err) => {
            if (seq !== loadSeq || isAbortError(err)) return;
            if (err && err.name === 'NotAllowedError' && !blocked) {
              blocked = true;
              stopSyncLoop();
              pauseAll();
              phase = 'ready';
              userPaused = true;
              onPauseChange(true);
            }
          });
        }
      });
      startSyncLoop();
    }

    function autoPause() {
      if (phase !== 'playing' && phase !== 'buffering') return;
      const master = activeSpecs[0]?.video;
      if (phase === 'buffering') {
        loadSeq += 1;
        cancelInflight();
      }
      stopSyncLoop();
      pauseAll();
      if (master && hasShownFrame && Number.isFinite(master.currentTime)) {
        pendingTime = master.currentTime;
        pendingSeekDisplay = true;
      }
      phase = 'ready';
      hideAllBadges();
    }

    function configure(
      specs,
      {
        inactiveSpecs = [],
        stageEl = null,
        targetTime = 0,
        showDecodedFrame = false,
        keepFrameOnSwap = false,
        immediate = false,
      } = {}
    ) {
      const seq = ++loadSeq;
      cancelInflight();
      stopSyncLoop();
      pauseAll();
      hideAllBadges();

      inactiveSpecs.forEach((spec) => {
        const existing = leases.get(spec.video);
        if (!existing || existing.url !== spec.url) {
          detachVideo(spec.video, spec.poster);
        }
      });

      activeSpecs = specs.map((spec) => {
        const existing = leases.get(spec.video);
        const sameUrl = Boolean(existing && existing.url === spec.url);
        const preserveCurrent = keepFrameOnSwap && showDecodedFrame && Boolean(existing) && !sameUrl;
        if (!sameUrl && !preserveCurrent) {
          detachVideo(spec.video, spec.poster);
        } else if (!showDecodedFrame) {
          setVideoPoster(spec.video, spec.poster);
          if (sameUrl && hasShownFrame) spec.video.load();
        }
        return {
          video: spec.video,
          url: spec.url,
          poster: spec.poster,
          clearPosterOnAttach: preserveCurrent,
        };
      });

      activeStage = stageEl;
      currentProgress = [];
      pendingTime = targetTime;
      pendingSeekDisplay = showDecodedFrame;
      hasShownFrame = showDecodedFrame;
      phase = 'idle';

      if (immediate) {
        startLoading(seq);
      } else if (inView || nearView) {
        scheduleLoad(seq, SCROLL_LOAD_DEBOUNCE_MS);
      }
    }

    function togglePause() {
      userPaused = !userPaused;
      onPauseChange(userPaused);

      if (userPaused) {
        forcePlay = false;
        if (phase === 'ready') {
          loadSeq += 1;
          cancelInflight();
        } else if (phase === 'playing' || phase === 'buffering') {
          const seq = ++loadSeq;
          cancelInflight();
          stopSyncLoop();
          pauseAll();
          const vids = activeSpecs.map((s) => s.video);
          const master = vids[0];
          const snapTime = master && master.readyState >= HTMLMediaElement.HAVE_METADATA
            ? master.currentTime
            : pendingTime;
          pendingTime = snapTime;
          pendingSeekDisplay = hasShownFrame;
          phase = 'ready';
          hideAllBadges();
          if (hasShownFrame) {
            vids.forEach((v, idx) => {
              if (idx === 0 || v.readyState < HTMLMediaElement.HAVE_METADATA) return;
              if (seq !== loadSeq) return;
              v.currentTime = clampTime(snapTime, v.duration);
            });
          }
        }
        return;
      }

      forcePlay = !inView;
      if (phase === 'ready') {
        playAllSynced(loadSeq);
      } else if (phase === 'idle' || phase === 'error') {
        startLoading(++loadSeq);
      }
    }

    function getPlaybackSnapshot() {
      const master = activeSpecs[0]?.video;
      if (
        hasShownFrame &&
        (phase === 'playing' || phase === 'ready') &&
        master &&
        master.readyState >= HTMLMediaElement.HAVE_METADATA
      ) {
        return { time: master.currentTime, hasShownFrame: true };
      }
      return { time: pendingTime, hasShownFrame: pendingSeekDisplay };
    }

    observeVisibility(observeEl, {
      onNearChange(isNear) {
        nearView = isNear;
        if (isNear) {
          if (!nearNotified && onNearView) {
            nearNotified = true;
            onNearView();
          }
          if (phase === 'idle' && activeSpecs.length > 0) {
            scheduleLoad(loadSeq, inView ? SCROLL_LOAD_DEBOUNCE_MS : PRELOAD_IDLE_DELAY_MS);
          }
        } else {
          clearDebounce();
          if (phase === 'loading') {
            loadSeq += 1;
            cancelInflight();
            phase = 'idle';
            hideAllBadges();
          }
        }
      },
      onViewChange(isVisible) {
        inView = isVisible;
        if (isVisible) {
          if (phase === 'idle' && activeSpecs.length > 0) {
            scheduleLoad(loadSeq, inView ? SCROLL_LOAD_DEBOUNCE_MS : PRELOAD_IDLE_DELAY_MS);
          } else if (phase === 'ready' && shouldPlay()) {
            playAllSynced(loadSeq);
          } else if (phase === 'loading') {
            if (!endForeground) endForeground = beginForegroundLoad();
            const snapshot = currentProgress.length === activeSpecs.length
              ? currentProgress
              : activeSpecs.map(() => ({ loaded: 0, total: 0, done: false }));
            updateLoadingBadges(snapshot);
          }
        } else {
          forcePlay = false;
          autoPause();
          if (phase === 'loading') {
            releaseForeground();
            hideAllBadges();
          }
        }
      },
    });

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        autoPause();
      } else if (phase === 'ready' && shouldPlay()) {
        playAllSynced(loadSeq);
      }
    });

    return {
      configure,
      togglePause,
      getPlaybackSnapshot,
    };
  }

  /**
   * Manages a standalone single video with native controls: stays paused on its
   * preview poster until readyState reaches HAVE_ENOUGH_DATA (canplaythrough)
   * and the video is in view, pausing automatically when scrolled off-screen.
   */
  function attachStandaloneVideo(video, { eager = false } = {}) {
    const stage = video.parentElement;
    if (!stage) throw new Error(`Video #${video.id} is missing a stage parent`);

    let inView = false;
    let nearView = false;
    let userPaused = false;
    let loadStarted = false;
    let hasError = false;
    let pauseIgnoreCount = 0;
    let loadTimer = null;

    video.autoplay = false;
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;

    const badge = createStatusBadge(stage, () => {
      hasError = false;
      loadStarted = true;
      video.preload = 'auto';
      video.load();
      syncStatus();
    });

    function isReady() {
      return video.readyState >= HTMLMediaElement.HAVE_ENOUGH_DATA;
    }

    function syncStatus() {
      if (hasError) {
        badge.showError('Failed to load video');
        return;
      }
      if (inView && !userPaused && !isReady()) {
        badge.showLoading('Loading…');
      } else {
        badge.hide();
      }
    }

    function beginLoad() {
      if (loadTimer !== null) {
        clearTimeout(loadTimer);
        loadTimer = null;
      }
      if (loadStarted) return;
      loadStarted = true;
      video.preload = 'auto';
      video.load();
      syncStatus();
    }

    function scheduleLoad() {
      if (loadStarted || loadTimer !== null) return;
      const delayMs = inView ? SCROLL_LOAD_DEBOUNCE_MS : PRELOAD_IDLE_DELAY_MS;
      loadTimer = setTimeout(() => {
        loadTimer = null;
        if (nearView || inView) beginLoad();
      }, delayMs);
    }

    function tryAutoPlay() {
      if (!inView || userPaused || document.hidden || hasError) return;
      if (!isReady() || !video.paused) return;
      const p = video.play();
      if (p && typeof p.catch === 'function') {
        p.catch((err) => {
          if (isAbortError(err)) return;
          if (err && err.name === 'NotAllowedError') {
            userPaused = true;
            syncStatus();
          }
        });
      }
    }

    function autoPause() {
      if (video.paused) return;
      pauseIgnoreCount += 1;
      video.pause();
    }

    function checkReady() {
      if (!isReady()) return;
      hasError = false;
      syncStatus();
      tryAutoPlay();
    }

    video.addEventListener('canplaythrough', checkReady);
    video.addEventListener('canplay', checkReady);
    video.addEventListener('progress', checkReady);

    video.addEventListener('playing', () => {
      if (!video.paused) pauseIgnoreCount = 0;
      hasError = false;
      badge.hide();
    });

    video.addEventListener('waiting', () => {
      if (inView && !userPaused && !video.paused) {
        badge.showLoading('Buffering…', 200);
      }
    });

    video.addEventListener('pause', () => {
      if (pauseIgnoreCount > 0) {
        pauseIgnoreCount -= 1;
        return;
      }
      if (document.hidden || !inView) return;
      userPaused = true;
      syncStatus();
    });

    video.addEventListener('play', () => {
      userPaused = false;
      if (!loadStarted) {
        loadStarted = true;
        video.preload = 'auto';
      }
      syncStatus();
    });

    video.addEventListener('error', () => {
      hasError = true;
      console.error(`Failed to load video #${video.id}:`, video.error);
      syncStatus();
    });

    observeVisibility(video, {
      onNearChange(isNear) {
        nearView = isNear;
        if (isNear) {
          scheduleLoad();
        } else if (loadTimer !== null) {
          clearTimeout(loadTimer);
          loadTimer = null;
        }
      },
      onViewChange(isVisible) {
        inView = isVisible;
        if (isVisible) {
          if (eager) beginLoad();
          else scheduleLoad();
          syncStatus();
          tryAutoPlay();
        } else {
          autoPause();
          badge.hide();
        }
      },
    });

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        autoPause();
      } else {
        tryAutoPlay();
      }
    });

    if (eager) beginLoad();
  }

  function attachWipeDrag(shell) {
    let activePointerId = null;

    function setWipeFromClientX(clientX) {
      const rect = shell.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.max(4, Math.min(96, ((clientX - rect.left) / rect.width) * 100));
      shell.style.setProperty('--wipe-pct', `${pct.toFixed(2)}%`);
    }

    function endDrag(e) {
      if (activePointerId === null || e.pointerId !== activePointerId) return;
      activePointerId = null;
    }

    shell.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || activePointerId !== null) return;
      if (e.target instanceof Element && e.target.closest('button')) return;
      activePointerId = e.pointerId;
      shell.setPointerCapture(e.pointerId);
      setWipeFromClientX(e.clientX);
    });
    shell.addEventListener('pointermove', (e) => {
      if (e.pointerId !== activePointerId) return;
      setWipeFromClientX(e.clientX);
    });
    shell.addEventListener('pointerup', endDrag);
    shell.addEventListener('pointercancel', endDrag);
    shell.addEventListener('lostpointercapture', endDrag);
  }

  /* =========================================================================
     0. Standalone Videos (Hold on Preview Until Loaded + Viewport Playback)
     ========================================================================= */
  attachStandaloneVideo(requireElement('hero-teaser-video'), { eager: true });
  attachStandaloneVideo(requireElement('sec4-openxr-overview'));
  attachStandaloneVideo(requireElement('sec5-everyone-video'));
  attachStandaloneVideo(requireElement('sec6-colab-video'));

  /* =========================================================================
     1. Section 01 — Pipeline Modality Explorer & Drag-to-Wipe Split
     ========================================================================= */
  (function initSec1() {
    const clipTabs = requireElement('sec1-clip-tabs');
    const modTabs = requireElement('sec1-mod-tabs');
    const wipeShell = requireElement('sec1-wipe-shell');
    const triptych = requireElement('sec1-triptych');
    const footer = requireElement('sec1-footer');
    const wipeTip = requireElement('sec1-wipe-tip');
    const vidLeft = requireElement('sec1-vid-left');
    const vidRight = requireElement('sec1-vid-right');
    const rightLabel = requireElement('sec1-right-label');
    const triIn = requireElement('sec1-tri-input');
    const triLmk = requireElement('sec1-tri-lmk');
    const triMesh = requireElement('sec1-tri-mesh');
    const viewBtn = requireElement('sec1-view-toggle');
    const playBtns = [
      requireElement('sec1-play-toggle'),
      requireElement('sec1-tri-play-toggle'),
    ];

    let curClip = 'expr_07';
    let curMod = 'full_mesh_overlay';
    let isTriptych = false;

    function wipeSpecs() {
      return [
        {
          video: vidLeft,
          url: `./assets/pipeline/${curClip}_input.mp4`,
          poster: getClipPoster(curClip, 'input'),
        },
        {
          video: vidRight,
          url: `./assets/pipeline/${curClip}_${curMod}.mp4`,
          poster: getClipPoster(curClip, curMod),
        },
      ];
    }

    function triptychSpecs() {
      return [
        {
          video: triIn,
          url: `./assets/pipeline/${curClip}_input.mp4`,
          poster: getClipPoster(curClip, 'input'),
        },
        {
          video: triLmk,
          url: `./assets/pipeline/${curClip}_landmarks_vit_large.mp4`,
          poster: getClipPoster(curClip, 'landmarks_vit_large'),
        },
        {
          video: triMesh,
          url: `./assets/pipeline/${curClip}_full_mesh_overlay.mp4`,
          poster: getClipPoster(curClip, 'full_mesh_overlay'),
        },
      ];
    }

    function applyViewChrome() {
      wipeShell.hidden = isTriptych;
      triptych.hidden = !isTriptych;
      wipeTip.hidden = isTriptych;
      footer.classList.toggle('pred-explorer-footer--end', isTriptych);
      viewBtn.textContent = isTriptych ? 'Switch to Split Wipe' : 'Switch to 3-Up View';
    }

    const group = createSyncedVideoGroup({
      observeEl: wipeShell.closest('.pred-explorer-card'),
      allVideos: [vidLeft, vidRight, triIn, triLmk, triMesh],
      stageEls: [wipeShell, triptych],
      onPauseChange: (paused) => syncPlayButtons(playBtns, paused),
      onNearView: () => {
        const urls = [];
        CLIP_IDS.forEach((clip) => {
          urls.push(
            getClipPoster(clip, 'input'),
            getClipPoster(clip, 'full_mesh_overlay'),
            getClipPoster(clip, 'landmarks_vit_large')
          );
        });
        preloadImages(urls);
      },
    });

    function configureGroup(opts) {
      rightLabel.textContent = getModLabel(curMod);
      group.configure(isTriptych ? triptychSpecs() : wipeSpecs(), {
        inactiveSpecs: isTriptych ? wipeSpecs() : triptychSpecs(),
        stageEl: isTriptych ? triptych : wipeShell,
        ...opts,
      });
    }

    configureGroup();

    clipTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-clip]');
      if (!btn || btn.dataset.clip === curClip) return;
      setActivePill(clipTabs, btn);
      curClip = btn.dataset.clip;
      configureGroup({
        targetTime: 0,
        showDecodedFrame: false,
        keepFrameOnSwap: false,
        immediate: true,
      });
    });

    modTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-mod]');
      if (!btn) return;
      if (btn.dataset.mod === curMod && !isTriptych) return;
      const snap = group.getPlaybackSnapshot();
      setActivePill(modTabs, btn);
      curMod = btn.dataset.mod;
      if (isTriptych) {
        isTriptych = false;
        applyViewChrome();
      }
      configureGroup({
        targetTime: snap.time,
        showDecodedFrame: snap.hasShownFrame,
        keepFrameOnSwap: true,
        immediate: true,
      });
    });

    viewBtn.addEventListener('click', () => {
      const snap = group.getPlaybackSnapshot();
      isTriptych = !isTriptych;
      applyViewChrome();
      configureGroup({
        targetTime: snap.time,
        showDecodedFrame: snap.hasShownFrame,
        keepFrameOnSwap: true,
        immediate: true,
      });
    });

    playBtns.forEach((btn) => btn.addEventListener('click', () => group.togglePause()));
    attachWipeDrag(wipeShell);
  })();

  /* =========================================================================
     2. Section 02 — Models (GLR Edge XXS, GLR ViT-Large, GMR Full Mesh)
     ========================================================================= */
  (function initSec2() {
    const tabs = requireElement('sec2-clip-tabs');
    const playBtn = requireElement('sec2-play-toggle');
    const vEdge = requireElement('sec2-vid-edge');
    const vVit = requireElement('sec2-vid-vit');
    const vGmr = requireElement('sec2-vid-gmr');
    const grid = vEdge.closest('.pred-tier-grid');

    let curClip = 'expr_07';

    function buildSpecs() {
      return [
        {
          video: vEdge,
          url: `./assets/models/${curClip}_landmarks_edge_xxs.mp4`,
          poster: getClipPoster(curClip, 'landmarks_edge_xxs'),
        },
        {
          video: vVit,
          url: `./assets/pipeline/${curClip}_landmarks_vit_large.mp4`,
          poster: getClipPoster(curClip, 'landmarks_vit_large'),
        },
        {
          video: vGmr,
          url: `./assets/models/${curClip}_gmr.mp4`,
          poster: getClipPoster(curClip, 'gmr'),
        },
      ];
    }

    const group = createSyncedVideoGroup({
      observeEl: grid,
      allVideos: [vEdge, vVit, vGmr],
      perVideoBadges: true,
      onPauseChange: (paused) => {
        playBtn.textContent = paused ? 'Play All 3' : 'Pause All 3';
      },
      onNearView: () => {
        const urls = [];
        CLIP_IDS.forEach((clip) => {
          urls.push(
            getClipPoster(clip, 'landmarks_edge_xxs'),
            getClipPoster(clip, 'landmarks_vit_large'),
            getClipPoster(clip, 'gmr')
          );
        });
        preloadImages(urls);
      },
    });

    group.configure(buildSpecs());

    tabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-clip]');
      if (!btn || btn.dataset.clip === curClip) return;
      setActivePill(tabs, btn);
      curClip = btn.dataset.clip;
      group.configure(buildSpecs(), {
        targetTime: 0,
        showDecodedFrame: false,
        keepFrameOnSwap: false,
        immediate: true,
      });
    });

    playBtn.addEventListener('click', () => group.togglePause());
  })();

  /* =========================================================================
     3. Section 03 — Multi-Stage 3D Fitting (GMR Init vs. JAX Fit)
     ========================================================================= */
  (function initSec3() {
    const tabs = requireElement('sec3-clip-tabs');
    const wipeShell = requireElement('sec3-wipe-shell');
    const duet = requireElement('sec3-duet');
    const footer = requireElement('sec3-footer');
    const vidLeft = requireElement('sec3-vid-left');
    const vidRight = requireElement('sec3-vid-right');
    const duetGmr = requireElement('sec3-duet-gmr');
    const duetFit = requireElement('sec3-duet-fit');
    const viewBtn = requireElement('sec3-view-toggle');
    const playBtns = [
      requireElement('sec3-play-toggle'),
      requireElement('sec3-duet-play-toggle'),
    ];

    let curClip = 'expr_07';
    let isDuet = false;

    function wipeSpecs() {
      return [
        {
          video: vidLeft,
          url: `./assets/models/${curClip}_gmr.mp4`,
          poster: getClipPoster(curClip, 'gmr'),
        },
        {
          video: vidRight,
          url: `./assets/pipeline/${curClip}_full_mesh_overlay.mp4`,
          poster: getClipPoster(curClip, 'full_mesh_overlay'),
        },
      ];
    }

    function duetSpecs() {
      return [
        {
          video: duetGmr,
          url: `./assets/models/${curClip}_gmr.mp4`,
          poster: getClipPoster(curClip, 'gmr'),
        },
        {
          video: duetFit,
          url: `./assets/pipeline/${curClip}_full_mesh_overlay.mp4`,
          poster: getClipPoster(curClip, 'full_mesh_overlay'),
        },
      ];
    }

    const group = createSyncedVideoGroup({
      observeEl: wipeShell.closest('.pred-explorer-card'),
      allVideos: [vidLeft, vidRight, duetGmr, duetFit],
      stageEls: [wipeShell, duet],
      onPauseChange: (paused) => syncPlayButtons(playBtns, paused),
      onNearView: () => {
        const urls = [];
        CLIP_IDS.forEach((clip) => {
          urls.push(getClipPoster(clip, 'gmr'), getClipPoster(clip, 'full_mesh_overlay'));
        });
        preloadImages(urls);
      },
    });

    function configureGroup(opts) {
      group.configure(isDuet ? duetSpecs() : wipeSpecs(), {
        inactiveSpecs: isDuet ? wipeSpecs() : duetSpecs(),
        stageEl: isDuet ? duet : wipeShell,
        ...opts,
      });
    }

    configureGroup();

    tabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-clip]');
      if (!btn || btn.dataset.clip === curClip) return;
      setActivePill(tabs, btn);
      curClip = btn.dataset.clip;
      configureGroup({
        targetTime: 0,
        showDecodedFrame: false,
        keepFrameOnSwap: false,
        immediate: true,
      });
    });

    viewBtn.addEventListener('click', () => {
      const snap = group.getPlaybackSnapshot();
      isDuet = !isDuet;
      wipeShell.hidden = isDuet;
      duet.hidden = !isDuet;
      footer.hidden = isDuet;
      viewBtn.textContent = isDuet ? 'Switch to Split Wipe' : 'Switch to Side-by-Side';
      configureGroup({
        targetTime: snap.time,
        showDecodedFrame: snap.hasShownFrame,
        keepFrameOnSwap: true,
        immediate: true,
      });
    });

    playBtns.forEach((btn) => btn.addEventListener('click', () => group.togglePause()));
    attachWipeDrag(wipeShell);
  })();

  /* =========================================================================
     4. Section 04 — Pose Stability (Input RGB vs. Full Mesh Overlay)
     ========================================================================= */
  (function initSecPose() {
    const wipeShell = requireElement('sec-pose-wipe-shell');
    const duet = requireElement('sec-pose-duet');
    const vidLeft = requireElement('sec-pose-vid-left');
    const vidRight = requireElement('sec-pose-vid-right');
    const duetLeft = requireElement('sec-pose-duet-left');
    const duetRight = requireElement('sec-pose-duet-right');
    const viewBtn = requireElement('sec-pose-view-toggle');
    const playBtns = [
      requireElement('sec-pose-play-toggle'),
      requireElement('sec-pose-duet-play-toggle'),
    ];

    const inputUrl = './assets/pose/pose_01_yaw90_pitch60_input.mp4';
    const meshUrl = './assets/pose/pose_01_yaw90_pitch60_full_mesh_overlay.mp4';
    const inputPoster = './assets/posters/pose_input_poster.jpg';
    const meshPoster = './assets/posters/pose_mesh_poster.jpg';

    let isDuet = false;

    const wipeSpecs = [
      { video: vidLeft, url: inputUrl, poster: inputPoster },
      { video: vidRight, url: meshUrl, poster: meshPoster },
    ];
    const duetSpecs = [
      { video: duetLeft, url: inputUrl, poster: inputPoster },
      { video: duetRight, url: meshUrl, poster: meshPoster },
    ];

    const group = createSyncedVideoGroup({
      observeEl: wipeShell.closest('.pred-explorer-card'),
      allVideos: [vidLeft, vidRight, duetLeft, duetRight],
      stageEls: [wipeShell, duet],
      onPauseChange: (paused) => syncPlayButtons(playBtns, paused),
    });

    group.configure(wipeSpecs, { inactiveSpecs: duetSpecs, stageEl: wipeShell });

    viewBtn.addEventListener('click', () => {
      const snap = group.getPlaybackSnapshot();
      isDuet = !isDuet;
      wipeShell.hidden = isDuet;
      duet.hidden = !isDuet;
      viewBtn.textContent = isDuet ? 'Switch to Split Wipe' : 'Switch to Side-by-Side';
      group.configure(isDuet ? duetSpecs : wipeSpecs, {
        inactiveSpecs: isDuet ? wipeSpecs : duetSpecs,
        stageEl: isDuet ? duet : wipeShell,
        targetTime: snap.time,
        showDecodedFrame: snap.hasShownFrame,
        keepFrameOnSwap: true,
        immediate: true,
      });
    });

    playBtns.forEach((btn) => btn.addEventListener('click', () => group.togglePause()));
    attachWipeDrag(wipeShell);
  })();

  /* =========================================================================
     5. Section 05 — OpenXR Avatar Matrix (4 Performances x 4 Avatars)
     ========================================================================= */
  (function initSec4() {
    const clipTabs = requireElement('sec4-clip-tabs');
    const avTabs = requireElement('sec4-avatar-tabs');
    const vid = requireElement('sec4-avatar-video');
    const stage = vid.parentElement;

    let curClip = 'expr_07';
    let curAvatar = '1';

    function buildSpecs() {
      return [
        {
          video: vid,
          url: `./assets/avatars/${curClip}_avatar${curAvatar}.mp4`,
          poster: getAvatarPoster(curClip, curAvatar),
        },
      ];
    }

    const group = createSyncedVideoGroup({
      observeEl: stage,
      allVideos: [vid],
      stageEls: [stage],
      nativeControls: true,
      onNearView: () => {
        const urls = [];
        CLIP_IDS.forEach((clip) => {
          AVATAR_IDS.forEach((av) => urls.push(getAvatarPoster(clip, av)));
        });
        preloadImages(urls);
      },
    });

    group.configure(buildSpecs(), { stageEl: stage });

    clipTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-clip]');
      if (!btn || btn.dataset.clip === curClip) return;
      setActivePill(clipTabs, btn);
      curClip = btn.dataset.clip;
      group.configure(buildSpecs(), {
        stageEl: stage,
        targetTime: 0,
        showDecodedFrame: false,
        keepFrameOnSwap: false,
        immediate: true,
      });
    });

    avTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-avatar]');
      if (!btn || btn.dataset.avatar === curAvatar) return;
      const snap = group.getPlaybackSnapshot();
      setActivePill(avTabs, btn);
      curAvatar = btn.dataset.avatar;
      group.configure(buildSpecs(), {
        stageEl: stage,
        targetTime: snap.time,
        showDecodedFrame: snap.hasShownFrame,
        keepFrameOnSwap: false,
        immediate: true,
      });
    });
  })();

  /* =========================================================================
     6. Section 06 — Out-of-Domain Static Showcase
     ========================================================================= */
  (function initOodGallery() {
    const shell = requireElement('sec5-ood-shell');
    const catTabs = requireElement('sec5-ood-cat-tabs');
    const modTabs = requireElement('sec5-ood-mod-tabs');
    const grid = requireElement('sec5-ood-grid');

    const OOD_MOD_ORDER = ['fit', 'landmarks', 'input'];
    const OOD_MOD_LABELS = {
      fit: 'GNM Fit',
      landmarks: 'Dense Landmarks',
      input: 'Input Image',
    };

    const cards = Array.from(grid.querySelectorAll('.pred-ood-card'));
    const cardSeqs = new WeakMap();
    let curCat = 'all';
    let oodPreloaded = false;

    observeVisibility(shell, {
      onNearChange(isNear) {
        if (!isNear || oodPreloaded) return;
        oodPreloaded = true;
        const urls = [];
        cards.forEach((card) => {
          const id = card.dataset.id;
          OOD_MOD_ORDER.forEach((mod) => urls.push(`./assets/ood/${id}_${mod}.jpg`));
        });
        preloadImages(urls);
      },
      onViewChange() {},
    });

    function setCardMod(card, mod) {
      const id = card.dataset.id;
      const label = OOD_MOD_LABELS[mod];
      if (!label) throw new Error(`Unknown OOD modality: ${mod}`);
      const title = card.dataset.title;
      if (!title) throw new Error(`Missing data-title on OOD card: ${id}`);
      const img = card.querySelector('img');
      const badge = card.querySelector('.pred-ood-mode');
      const nextSrc = `./assets/ood/${id}_${mod}.jpg`;
      const seq = (cardSeqs.get(card) || 0) + 1;
      cardSeqs.set(card, seq);
      card.dataset.mod = mod;

      const commit = (resolvedSrc) => {
        if (cardSeqs.get(card) !== seq) return;
        if (img) {
          if (img.getAttribute('src') !== resolvedSrc) img.src = resolvedSrc;
          img.dataset.srcUrl = nextSrc;
          img.alt = `${title} (${label})`;
        }
        if (badge) badge.textContent = label;
      };

      const cached = imageBlobs.get(nextSrc);
      if (cached) {
        commit(cached);
        return;
      }
      loadImageBlob(nextSrc, 'high')
        .then(commit)
        .catch((err) => {
          console.error(`Failed to load OOD image: ${nextSrc}`, err);
        });
    }

    cards.forEach((card) => {
      card.dataset.mod = 'fit';
      const cycle = () => {
        const cur = card.dataset.mod;
        const next = OOD_MOD_ORDER[(OOD_MOD_ORDER.indexOf(cur) + 1) % OOD_MOD_ORDER.length];
        setCardMod(card, next);
      };
      card.addEventListener('click', cycle);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          cycle();
        }
      });
    });

    catTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-cat]');
      if (!btn || btn.dataset.cat === curCat) return;
      setActivePill(catTabs, btn);
      curCat = btn.dataset.cat;
      cards.forEach((card) => {
        card.hidden = curCat !== 'all' && card.dataset.cat !== curCat;
      });
    });

    modTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-mod]');
      if (!btn) return;
      setActivePill(modTabs, btn);
      const mod = btn.dataset.mod;
      cards.forEach((card) => setCardMod(card, mod));
    });
  })();

  /* =========================================================================
     7. Copy Button (Quickstart)
     ========================================================================= */
  (function initCopy() {
    const btn = requireElement('copy-quickstart-btn');
    const code = requireElement('quickstart-code');
    let resetTimer = null;
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent.trim());
        btn.textContent = 'Copied!';
        btn.classList.add('is-copied');
        if (resetTimer !== null) clearTimeout(resetTimer);
        resetTimer = setTimeout(() => {
          resetTimer = null;
          btn.textContent = 'Copy';
          btn.classList.remove('is-copied');
        }, 1800);
      } catch (err) {
        console.error('Failed to copy quickstart snippet:', err);
      }
    });
  })();

  /* =========================================================================
     8. Section 07 — Quick Start Model Weights Host Switcher (HF / Kaggle)
     ========================================================================= */
  (function initWeightsHostSwitcher() {
    const tabs = requireElement('quickstart-weights-host-tabs');
    const linksWrap = requireElement('quickstart-weights-links');
    const note = requireElement('quickstart-weights-note');

    const links = Array.from(linksWrap.querySelectorAll('a.pred-weight-btn'));
    const notes = {
      hf: 'Downloaded automatically on first use via Hugging Face.',
      kaggle: 'Set source=GNMRemoteSource.KAGGLE (requires pip install kagglehub).',
    };
    let curHost = 'hf';

    tabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-host]');
      if (!btn) return;
      const host = btn.dataset.host;
      if (host !== 'hf' && host !== 'kaggle') {
        throw new Error(`Unknown weights host: ${host}`);
      }
      if (host === curHost) return;
      curHost = host;

      setActivePill(tabs, btn);
      links.forEach((a) => {
        const targetHref = host === 'kaggle' ? a.dataset.kaggle : a.dataset.hf;
        if (!targetHref) throw new Error(`Missing data-${host} on weights link`);
        a.href = targetHref;
      });
      note.textContent = notes[host];
    });
  })();
})();
