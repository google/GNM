/* ==========================================================================
   GNM Ecosystem — Shared Navigation, Scrollspy & Quick-Start
   ========================================================================== */

(function () {
  'use strict';

  /* ------------------------------------------------------------------------
     1. Floating Nav Elevation on Scroll
     ------------------------------------------------------------------------ */
  const floatingNav = document.querySelector('.floating-nav');
  if (floatingNav) {
    const syncNavScroll = () => {
      floatingNav.classList.toggle('is-scrolled', window.scrollY > 24);
    };
    window.addEventListener('scroll', syncNavScroll, { passive: true });
    syncNavScroll();
  }

  /* ------------------------------------------------------------------------
     2. Active-Section Scrollspy for Floating Nav Links
     ------------------------------------------------------------------------ */
  const spyLinks = Array.from(document.querySelectorAll('[data-scrollspy]'));
  const spyTargets = spyLinks
    .map((link) => ({
      link,
      id: link.dataset.scrollspy,
      el: document.getElementById(link.dataset.scrollspy),
    }))
    .filter((item) => item.el);

  if (spyTargets.length > 0 && 'IntersectionObserver' in window) {
    const setActive = (activeId) => {
      spyLinks.forEach((a) => {
        a.classList.toggle('is-active', a.dataset.scrollspy === activeId);
      });
    };

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setActive(entry.target.id);
          }
        });
      },
      { rootMargin: '-28% 0px -58% 0px', threshold: 0 }
    );

    spyTargets.forEach(({ el }) => observer.observe(el));

    window.addEventListener(
      'scroll',
      () => {
        if (window.scrollY < 160) {
          setActive('');
        }
      },
      { passive: true }
    );
  }

  /* ------------------------------------------------------------------------
     2b. Fast Animated Smooth Scroll for In-Page Anchor Links
     ------------------------------------------------------------------------ */
  let activeScrollRaf = null;

  function animateScrollTo(targetY, durationMs) {
    if (activeScrollRaf !== null) {
      cancelAnimationFrame(activeScrollRaf);
      activeScrollRaf = null;
    }

    const startY = window.scrollY || window.pageYOffset || 0;
    const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    const destY = Math.min(Math.max(0, targetY), maxScroll);
    const delta = destY - startY;
    if (Math.abs(delta) < 2) return;

    const root = document.documentElement;
    const prevBehavior = root.style.scrollBehavior;
    root.style.scrollBehavior = 'auto';

    let cancelled = false;
    const cancel = () => {
      cancelled = true;
      if (activeScrollRaf !== null) {
        cancelAnimationFrame(activeScrollRaf);
        activeScrollRaf = null;
      }
      root.style.scrollBehavior = prevBehavior;
      cleanup();
    };
    const cleanup = () => {
      window.removeEventListener('wheel', cancel);
      window.removeEventListener('touchstart', cancel);
      window.removeEventListener('keydown', cancel);
    };
    window.addEventListener('wheel', cancel, { passive: true, once: true });
    window.addEventListener('touchstart', cancel, { passive: true, once: true });
    window.addEventListener('keydown', cancel, { passive: true, once: true });

    const startTime = performance.now();
    const step = (now) => {
      if (cancelled) return;
      const t = Math.min(1, (now - startTime) / durationMs);
      // Fast ease-in-out cubic: visibly glides past intermediate content, settles crisply.
      const eased = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      window.scrollTo(0, Math.round(startY + delta * eased));
      if (t < 1) {
        activeScrollRaf = requestAnimationFrame(step);
      } else {
        activeScrollRaf = null;
        root.style.scrollBehavior = prevBehavior;
        cleanup();
      }
    };
    activeScrollRaf = requestAnimationFrame(step);
  }

  document.querySelectorAll('a[href^="#"]:not([data-jump])').forEach((link) => {
    const href = link.getAttribute('href');
    if (!href || href === '#') return;
    link.addEventListener('click', (ev) => {
      const targetId = href.slice(1);
      const targetEl = document.getElementById(targetId);
      if (!targetEl) return;
      ev.preventDefault();
      const navOffset = floatingNav ? 72 : 12;
      const targetY = targetId === 'top'
        ? 0
        : targetEl.getBoundingClientRect().top + (window.scrollY || window.pageYOffset || 0) - navOffset;
      animateScrollTo(targetY, 580);
      if (window.history && window.history.replaceState) {
        try {
          window.history.replaceState(null, '', href);
        } catch (_) {}
      }
    });
  });

  /* ------------------------------------------------------------------------
     3. Hero Splash & Media Graceful Fallbacks
     ------------------------------------------------------------------------ */
  const heroBg = document.querySelector('.hero-bg-layer');
  const heroSplash = document.querySelector('.hero-splash-img');
  if (heroBg && heroSplash) {
    const markSplashLoaded = () => {
      if (heroSplash.naturalWidth > 0) {
        heroSplash.classList.remove('is-missing');
        heroBg.classList.add('has-splash');
      }
    };
    const markSplashMissing = () => {
      heroSplash.classList.add('is-missing');
      heroBg.classList.remove('has-splash');
    };
    heroSplash.addEventListener('load', markSplashLoaded);
    heroSplash.addEventListener('error', markSplashMissing);
    if (heroSplash.complete) {
      if (heroSplash.naturalWidth > 0) {
        markSplashLoaded();
      } else {
        markSplashMissing();
      }
    }
  }

  document.querySelectorAll('img[data-fallback]').forEach((img) => {
    const onError = () => img.classList.add('is-missing');
    const onLoad = () => {
      if (img.naturalWidth > 0) {
        img.classList.remove('is-missing');
      } else {
        img.classList.add('is-missing');
      }
    };
    img.addEventListener('error', onError);
    img.addEventListener('load', onLoad);
    if (img.complete && img.naturalWidth === 0) {
      onError();
    }
  });

  document.querySelectorAll('video[data-fallback]').forEach((vid) => {
    const hideVideo = () => vid.classList.add('is-missing');
    const showVideo = () => vid.classList.remove('is-missing');
    vid.addEventListener('error', hideVideo);
    vid.addEventListener('loadeddata', showVideo);
    const source = vid.querySelector('source');
    if (source) {
      source.addEventListener('error', hideVideo);
    }
  });

  /* ------------------------------------------------------------------------
     4. Quick-Start Install Categories, Sub-Options & Copy Button
     ------------------------------------------------------------------------ */
  const INSTALL_CATALOG = {
    full: {
      suboptions: [],
      lines: [
        '# Clone the repository',
        'git clone https://github.com/google/gnm.git',
        'cd gnm',
        '',
        '# Install the full GNM Ecosystem',
        'pip install -e ".[all]"',
      ],
    },
    models: {
      suboptions: [
        {
          id: 'tensorflow',
          label: 'TensorFlow',
          lines: [
            '# Clone the repository',
            'git clone https://github.com/google/gnm.git',
            'cd gnm',
            '',
            '# Install Human Models with TensorFlow backend',
            'pip install -e .',
          ],
        },
        {
          id: 'jax',
          label: 'JAX',
          lines: [
            '# Clone the repository',
            'git clone https://github.com/google/gnm.git',
            'cd gnm',
            '',
            '# Install Human Models with JAX backend',
            'pip install -e ".[jax]"',
          ],
        },
        {
          id: 'pytorch',
          label: 'PyTorch',
          lines: [
            '# Clone the repository',
            'git clone https://github.com/google/gnm.git',
            'cd gnm',
            '',
            '# Install Human Models with PyTorch backend',
            'pip install -e ".[pytorch]"',
          ],
        },
      ],
    },
    prediction: {
      suboptions: [
        {
          id: 'jax',
          label: 'JAX',
          lines: [
            '# Clone the repository',
            'git clone https://github.com/google/gnm.git',
            'cd gnm',
            '',
            '# Install GNM Prediction (JAX)',
            'pip install -e ".[predict-all]"',
          ],
        },
      ],
    },
  };

  const qsCodeEl = document.getElementById('quickstart-code');
  const qsCatTabs = Array.from(document.querySelectorAll('[data-qs-cat]'));
  const qsSubheadEl = document.getElementById('quickstart-subhead');
  const qsSubtabsEl = document.getElementById('quickstart-subtabs');
  const qsCopyBtn = document.getElementById('qs-copy-btn');

  let activeCatKey = 'full';
  let activeSubByCat = {
    models: 'tensorflow',
    prediction: 'jax',
  };
  let activeLines = INSTALL_CATALOG.full.lines;

  function renderCodeLines(lines) {
    activeLines = lines;
    qsCodeEl.innerHTML = lines
      .map((line) => {
        if (!line) return '';
        if (line.startsWith('#')) {
          return '<span class="cmd-comment">' + line + '</span>';
        }
        return '<span class="cmd-prompt">$ </span>' + line;
      })
      .join('\n');
  }

  function renderCategory(catKey) {
    const category = INSTALL_CATALOG[catKey];
    if (!qsCodeEl || !category) return;
    activeCatKey = catKey;

    qsCatTabs.forEach((btn) => {
      const isCurrent = btn.dataset.qsCat === catKey;
      btn.classList.toggle('is-active', isCurrent);
      btn.setAttribute('aria-selected', isCurrent ? 'true' : 'false');
    });

    const subs = category.suboptions || [];
    if (!subs.length) {
      if (qsSubheadEl) qsSubheadEl.hidden = true;
      if (qsSubtabsEl) qsSubtabsEl.innerHTML = '';
      renderCodeLines(category.lines);
      return;
    }

    const chosenId = activeSubByCat[catKey] || subs[0].id;
    const chosenSub = subs.find((s) => s.id === chosenId) || subs[0];
    activeSubByCat[catKey] = chosenSub.id;

    if (qsSubheadEl) qsSubheadEl.hidden = false;
    if (qsSubtabsEl) {
      qsSubtabsEl.innerHTML = '';
      subs.forEach((sub) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'qs-subtab' + (sub.id === chosenSub.id ? ' is-active' : '');
        btn.setAttribute('role', 'tab');
        btn.setAttribute('aria-selected', sub.id === chosenSub.id ? 'true' : 'false');
        btn.dataset.qsSub = sub.id;
        btn.textContent = sub.label;
        btn.addEventListener('click', () => {
          activeSubByCat[catKey] = sub.id;
          renderCategory(catKey);
        });
        qsSubtabsEl.appendChild(btn);
      });
    }
    renderCodeLines(chosenSub.lines);
  }

  if (qsCatTabs.length > 0 && qsCodeEl) {
    qsCatTabs.forEach((btn) => {
      btn.addEventListener('click', () => renderCategory(btn.dataset.qsCat));
    });
    renderCategory('full');
  }

  if (qsCopyBtn) {
    qsCopyBtn.addEventListener('click', () => {
      const plainCommands = (activeLines || []).filter((l) => l && !l.startsWith('#')).join('\n');
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard
          .writeText(plainCommands)
          .then(() => {
            qsCopyBtn.classList.add('is-copied');
            qsCopyBtn.textContent = 'Copied';
            setTimeout(() => {
              qsCopyBtn.classList.remove('is-copied');
              qsCopyBtn.textContent = 'Copy';
            }, 1800);
          })
          .catch(() => {});
      }
    });
  }
})();
