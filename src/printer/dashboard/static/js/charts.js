// Equity chart page wiring: fetches /api/equity data and renders it with
// PrinterChart (pchart.js). Owns page state — ranges, selection, htmx re-init.

// Compare-chart series palette: fixed order, CVD-validated for the dark theme.
var CHART_COLORS = [
    '#3987e5', '#008300', '#d55181', '#c98500',
    '#199e70', '#d95926', '#9085e9', '#e66767'
];

function toPoints(data, key) {
    return data
        .filter(function(d) { return d[key] !== undefined; })
        .map(function(d) { return { t: d.timestamp, v: d[key] }; });
}

// ── Range selection ─────────────────────────────────────────────────────────
// A selection is {range, start, end}: a preset key with blank dates, or
// 'custom' with one or both ET calendar dates (YYYY-MM-DD). It lives on the
// range bar, which outlives the charts it drives — the 30s force-refresh
// re-runs the chart initializers over the same bar.

function defaultSel() {
    return { range: 'all', start: '', end: '' };
}

// The bar is absent only if a page drops the footer; fall back rather than throw.
function rangeSel(bar) {
    return (bar && bar._rangeSel) || defaultSel();
}

function rangeQuery(sel) {
    var q = 'range=' + encodeURIComponent(sel.range);
    if (sel.start) q += '&start=' + encodeURIComponent(sel.start);
    if (sel.end) q += '&end=' + encodeURIComponent(sel.end);
    return q;
}

// Today in ET — the basis the API reads the dates on, so the max is what the
// operator can actually chart no matter which timezone the browser sits in.
function etToday() {
    return new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
}

// 'YYYY-MM-DD' -> 'Mar 3'. Parsed as a local date (not the UTC that Date would
// infer from the bare ISO form) so the label can't slip a day west of GMT.
function shortDate(iso) {
    var p = iso.split('-');
    return new Date(p[0], p[1] - 1, p[2])
        .toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

// Every range but 'all' is a bounded window, where empty means "none here" —
// the unqualified copy would read as "this session never had data".
function emptyState(sel, headline, hint) {
    if (sel.range !== 'all') {
        return '<div class="empty-state"><p>No P&amp;L data in this range</p></div>';
    }
    return '<div class="empty-state"><p>' + headline + '</p>'
        + (hint ? '<small>' + hint + '</small>' : '') + '</div>';
}

// ── As-of caption ───────────────────────────────────────────────────────────
// A refetch that fails (a phone waking before its network is back) keeps the
// chart it had and flags the caption; the next refresh retries. Only a first
// load with nothing on screen falls back to the unavailable state.

function asOfEl(el) {
    return el.parentElement && el.parentElement.querySelector('.chart-asof');
}

function setAsOf(el, text) {
    var asof = asOfEl(el);
    if (!asof) return;
    asof.textContent = text;
    asof.classList.remove('stale');
}

function markAsOfStale(el) {
    var asof = asOfEl(el);
    if (!asof || asof.classList.contains('stale')) return;
    asof.classList.add('stale');
    asof.textContent += ' · update failed, retrying';
}

function rangeLabel(sel) {
    if (sel.range !== 'custom') return 'Custom ▾';
    if (sel.start && sel.end) return shortDate(sel.start) + ' – ' + shortDate(sel.end);
    if (sel.start) return 'Since ' + shortDate(sel.start);
    return 'Through ' + shortDate(sel.end);
}

// Wire one range bar; `onApply` reloads whatever chart it drives. Guarded once
// per bar: htmx swaps and the 30s body refresh both re-run initAllCharts over
// surviving DOM, so re-adding listeners here would stack them.
function wireRangeBar(bar, onApply) {
    if (!bar || bar._wired) return;
    bar._wired = true;

    var pop = bar.dataset.pop && document.getElementById(bar.dataset.pop);
    var form = pop && pop.querySelector('.range-pop-form');
    var err = pop && pop.querySelector('.range-pop-err');
    var startInput = form && form.elements.start;
    var endInput = form && form.elements.end;
    var buttons = bar.querySelectorAll('.range-btn');
    var customBtn = bar.querySelector('.range-btn-custom');

    function sync(sel) {
        buttons.forEach(function(b) {
            b.classList.toggle('active', b.dataset.range === sel.range);
        });
        if (customBtn) customBtn.textContent = rangeLabel(sel);
    }

    function apply(sel) {
        bar._rangeSel = sel;
        sync(sel);
        onApply();
    }

    function showError(msg) {
        if (!err) return;
        err.textContent = msg;
        err.hidden = false;
    }

    bar.addEventListener('click', function(e) {
        var btn = e.target.closest('.range-btn');
        if (!btn || btn.dataset.range === 'custom') return;
        apply({ range: btn.dataset.range, start: '', end: '' });
    });

    if (!form) { sync(rangeSel(bar)); return; }

    // Prefill from the live selection each time the panel opens, so a dismissed
    // edit doesn't linger as the next open's starting point.
    pop.addEventListener('beforetoggle', function(e) {
        if (e.newState !== 'open') return;
        var sel = rangeSel(bar);
        var today = etToday();
        startInput.value = sel.range === 'custom' ? sel.start : '';
        endInput.value = sel.range === 'custom' ? sel.end : '';
        startInput.max = today;
        endInput.max = today;
        if (err) err.hidden = true;
    });

    // Open the calendar from anywhere in the field, not just the small native
    // indicator — picking a day is the point of the control, and typing still
    // works through the date segments once it's up.
    [startInput, endInput].forEach(function(input) {
        input.addEventListener('click', function() {
            // Browser API boundary: unsupported (older Firefox) or already-open
            // both surface as a throw, and neither is worth interrupting for.
            try { input.showPicker(); } catch (_) { /* keep the typed path */ }
        });
    });

    form.addEventListener('submit', function(e) {
        e.preventDefault();
        var start = startInput.value;
        var end = endInput.value;
        if (!start && !end) return showError('Pick a start or end date.');
        if (start && end && start > end) return showError('Start date is after the end date.');
        if (err) err.hidden = true;
        pop.hidePopover();
        apply({ range: 'custom', start: start, end: end });
    });

    form.addEventListener('click', function(e) {
        if (!e.target.closest('[data-act="clear"]')) return;
        startInput.value = '';
        endInput.value = '';
        if (err) err.hidden = true;
        pop.hidePopover();
        apply(defaultSel());
    });

    sync(rangeSel(bar));
}

// ── Single-session equity chart (session detail page) ───────────────────────

function initEquityChart(el) {
    var url = el.getAttribute('data-url');
    if (!url) return;
    if (el._chartInit) return;
    el._chartInit = true;

    var bar = el.parentElement && el.parentElement.querySelector('.chart-range');

    function loadRange() {
        var sel = rangeSel(bar);
        // Keep any existing chart visible during the fetch (avoids a flash on the
        // 30s auto-refresh); only show a placeholder on the very first load.
        if (!el._equityChart) {
            el.innerHTML = '<div class="empty-state"><p>Loading...</p></div>';
        }

        fetch(url + '?' + rangeQuery(sel))
            .then(function(r) {
                if (!r.ok) throw new Error('HTTP ' + r.status);
                return r.json();
            })
            .then(function(data) {
                if (el._equityChart) { el._equityChart.destroy(); el._equityChart = null; }
                if (!data.length) {
                    el.innerHTML = emptyState(sel, 'No P&amp;L data',
                        'P&amp;L snapshots are captured at the end of each cycle');
                    return;
                }

                var series = [{
                    points: toPoints(data, 'pnl'),
                    kind: 'area',
                    variant: 'accent',
                    label: 'P&L',
                }];
                var benchPoints = toPoints(data, 'benchmark_pnl');
                if (benchPoints.length) {
                    series.push({
                        points: benchPoints,
                        kind: 'line',
                        variant: 'bench',
                        label: el.dataset.benchmark || 'Benchmark',
                    });
                }
                el._equityChart = PrinterChart.render(el, { series: series, legend: series.length > 1 });

                // Chart plots end-of-cycle snapshots, which trail the live header on a
                // sleeping session — label the last point so the gap reads as cadence.
                var last = new Date(data[data.length - 1].timestamp * 1000);
                setAsOf(el, 'snapshots as of ' + last.toLocaleString() + ' (local)');
            })
            .catch(function(err) {
                console.error('[charts] equity chart failed:', err);
                if (el._equityChart) return markAsOfStale(el);
                el.innerHTML = '<div class="empty-state"><p>Chart unavailable</p></div>';
            });
    }

    wireRangeBar(bar, loadRange);
    loadRange();
}

// ── Aggregate + comparison charts (home page) ───────────────────────────────

var _compareChart = null;
var _chartAbort = null;

// Window for the home aggregate/compare chart — one bar drives both views.
function compareSel() {
    return rangeSel(document.querySelector('#compare-bar .chart-range'));
}

function _resetChartAbort() {
    if (_chartAbort) _chartAbort.abort();
    _chartAbort = new AbortController();
}

function _removeCompareChart() {
    if (_compareChart) { _compareChart.destroy(); _compareChart = null; }
}

function initAggregateChart(el) {
    _resetChartAbort();
    // Placeholder only on first load — keep the old chart up during refetch.
    if (!_compareChart) {
        el.innerHTML = '<div class="empty-state"><p>Loading...</p></div>';
    }

    var sel = compareSel();
    fetch('/api/equity/aggregate?' + rangeQuery(sel), { signal: _chartAbort.signal })
        .then(function(r) {
            if (!r.ok) throw new Error('HTTP ' + r.status);
            return r.json();
        })
        .then(function(data) {
            _removeCompareChart();

            if (!data.length) {
                el.innerHTML = emptyState(sel, 'No P&amp;L data yet',
                    'P&amp;L snapshots are captured while strategies run');
                return;
            }
            _compareChart = PrinterChart.render(el, {
                series: [{
                    points: toPoints(data, 'pnl'),
                    kind: 'area',
                    variant: 'accent',
                }],
            });

            var last = new Date(data[data.length - 1].timestamp * 1000);
            setAsOf(el, 'Portfolio, as of ' + last.toLocaleString() + ' (local)');
        })
        .catch(function(err) {
            if (err.name === 'AbortError') return;
            console.error('[charts] aggregate chart failed:', err);
            if (_compareChart) return markAsOfStale(el);
            el.innerHTML = '<div class="empty-state"><p>Chart unavailable</p></div>';
        });
}

function initCompareChart(el, sessionIds) {
    _resetChartAbort();
    // Placeholder only on first load — keep the old chart up during refetch.
    if (!_compareChart) {
        el.innerHTML = '<div class="empty-state"><p>Loading...</p></div>';
    }

    var sel = compareSel();
    fetch('/api/equity/compare?session_ids=' + sessionIds.join(',') + '&' + rangeQuery(sel), { signal: _chartAbort.signal })
        .then(function(r) {
            if (!r.ok) throw new Error('HTTP ' + r.status);
            return r.json();
        })
        .then(function(data) {
            _removeCompareChart();

            var hasSeries = Object.keys(data.series).some(function(sid) {
                return data.series[sid].length > 0;
            });
            if (!hasSeries) {
                el.innerHTML = emptyState(sel, 'No P&amp;L data for selected sessions');
                return;
            }

            var series = [];
            var i = 0;
            var maxTs = 0;
            Object.keys(data.series).forEach(function(sid) {
                var points = data.series[sid];
                // Empty series still consumes a palette slot, so a session keeps
                // its color as siblings gain or lose data.
                if (!points.length) { i++; return; }

                series.push({
                    points: toPoints(points, 'pnl'),
                    kind: 'line',
                    color: CHART_COLORS[i % CHART_COLORS.length],
                    label: data.labels[sid] || sid.slice(0, 8),
                });
                maxTs = Math.max(maxTs, points[points.length - 1].timestamp);
                i++;
            });
            _compareChart = PrinterChart.render(el, { series: series, legend: true });

            if (maxTs) {
                var last = new Date(maxTs * 1000);
                var label = 'Comparing ' + sessionIds.length + (sessionIds.length === 1 ? ' Session' : ' Sessions');
                setAsOf(el, label + ', as of ' + last.toLocaleString() + ' (local)');
            }
        })
        .catch(function(err) {
            if (err.name === 'AbortError') return;
            console.error('[charts] compare chart failed:', err);
            if (_compareChart) return markAsOfStale(el);
            el.innerHTML = '<div class="empty-state"><p>Comparison chart unavailable</p></div>';
        });
}

// ── Selection state (survives HTMX swaps) ────────────────────────────────────

var _selectedIds = new Set();
var _debounceTimer = null;

function getCheckedSessionIds() {
    return Array.from(_selectedIds);
}

function onSessionToggle(cb) {
    if (cb.checked) {
        _selectedIds.add(cb.value);
    } else {
        _selectedIds.delete(cb.value);
    }
    updateCompareBar();
}

function updateCompareBar() {
    var ids = getCheckedSessionIds();
    var el = document.getElementById('compare-chart');
    if (!el) return;

    if (ids.length >= 1) {
        // Debounced chart load (300ms)
        if (_debounceTimer) clearTimeout(_debounceTimer);
        _debounceTimer = setTimeout(function() {
            var el = document.getElementById('compare-chart');
            if (el) initCompareChart(el, getCheckedSessionIds());
        }, 300);
    } else {
        if (_debounceTimer) { clearTimeout(_debounceTimer); _debounceTimer = null; }
        initAggregateChart(el);
    }

    syncSelectAll();
    applyRowHighlights();
}

// A group's select-all ticks only the rows of its own table.
function toggleAllSessions(selectAll) {
    var cbs = selectAll.closest('table').querySelectorAll('.session-cb');
    for (var i = 0; i < cbs.length; i++) {
        if (selectAll.checked) {
            _selectedIds.add(cbs[i].value);
        } else {
            _selectedIds.delete(cbs[i].value);
        }
        cbs[i].checked = selectAll.checked;
    }
    updateCompareBar();
}


function syncSelectAll() {
    document.querySelectorAll('.select-all').forEach(function(selectAll) {
        var cbs = Array.from(selectAll.closest('table').querySelectorAll('.session-cb'));
        selectAll.checked = cbs.length > 0 && cbs.every(function(cb) { return cb.checked; });
    });
}

function applyRowHighlights() {
    var cbs = document.querySelectorAll('.session-cb');
    for (var i = 0; i < cbs.length; i++) {
        var row = cbs[i].closest('tr');
        if (row) {
            if (_selectedIds.has(cbs[i].value)) {
                row.classList.add('row-selected');
            } else {
                row.classList.remove('row-selected');
            }
        }
    }
}

function restoreCheckboxState() {
    var cbs = document.querySelectorAll('.session-cb');
    for (var i = 0; i < cbs.length; i++) {
        cbs[i].checked = _selectedIds.has(cbs[i].value);
    }
    // Prune IDs for sessions that no longer exist in the DOM
    var domIds = new Set();
    for (var i = 0; i < cbs.length; i++) {
        domIds.add(cbs[i].value);
    }
    _selectedIds.forEach(function(id) {
        if (!domIds.has(id)) _selectedIds.delete(id);
    });
    syncSelectAll();
    applyRowHighlights();
}

// ── Auto-initialize ─────────────────────────────────────────────────────────

// Wire the home chart's range bar. Picking a window re-renders whichever view
// (aggregate vs. selected-session compare) is active via updateCompareBar().
function wireCompareRange() {
    wireRangeBar(document.querySelector('#compare-bar .chart-range'), updateCompareBar);
}

function initAllCharts(force) {
    if (force) {
        document.querySelectorAll('.chart-container[data-url]').forEach(function(el) {
            el._chartInit = false;
        });
    }
    document.querySelectorAll('.chart-container[data-url]').forEach(initEquityChart);
    wireCompareRange();
    var el = document.getElementById('compare-chart');
    if (el) {
        if (_selectedIds.size >= 1) {
            if (force) initCompareChart(el, getCheckedSessionIds());
        } else if (force || !_compareChart) {
            initAggregateChart(el);
        }
    }
}

document.addEventListener('DOMContentLoaded', initAllCharts);
document.body.addEventListener('htmx:afterSwap', function(evt) {
    // ~15 swaps land per refresh tick; skip the DOM scans unless the swap
    // could actually contain a chart container or session checkbox.
    var t = evt.detail.target;
    if (!t || !t.querySelector('.chart-container, .session-cb, #compare-chart')) return;
    initAllCharts();
    restoreCheckboxState();
});
document.body.addEventListener('refresh', function() {
    initAllCharts(true);
});
