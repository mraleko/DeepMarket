let stockChart = null;
let latestHistoricalPrice = null;
let currentTicker = '^GSPC';


async function loadStockData(ticker = currentTicker) {
    currentTicker = ticker.toUpperCase();

    const periodBtn = document.querySelector('#time-filters .time-button.active');
    const period = periodBtn?.dataset.period || '6m';

    const predictionEl = DOM.getElement('prediction-value');
    if (predictionEl) {
        predictionEl.innerHTML = '<span class="loading">Loading predictions</span>';
    }

    const priceSpan = DOM.getElement('current-price');
    if (priceSpan) {
        priceSpan.textContent = '';
    }

    updateStockTitle(currentTicker, 'Loading...');
    showChartLoading();

    try {
        const [stockData, predictionData] = await Promise.all([
            API.fetchStockData(currentTicker, period),
            API.fetchPredictions(currentTicker)
        ]);

        const stockName = predictionData.stock_name || currentTicker;
        updateStockTitle(currentTicker, stockName);

        updateStockChart(stockData, predictionData);
        updatePredictionInfo(predictionData);
    } catch (error) {
        console.error('Error loading stock data:', error);
        DOM.showError(predictionEl, `Failed to load data for ${currentTicker}`);
        hideChartLoading();
    }
}


function showChartLoading() {
    if (stockChart) {
        stockChart.destroy();
        stockChart = null;
    }

    const chartContainer = document.querySelector('.chart-container');
    if (chartContainer) {
        let overlay = chartContainer.querySelector('.chart-loading-overlay');
        if (!overlay) {
            overlay = document.createElement('div');
            overlay.className = 'chart-loading-overlay';
            overlay.innerHTML = '<div class="chart-loading-spinner"></div><div>Loading chart</div>';
            chartContainer.appendChild(overlay);
        }
        overlay.style.display = 'flex';
    }
}


function hideChartLoading() {
    const overlay = document.querySelector('.chart-loading-overlay');
    if (overlay) {
        overlay.style.display = 'none';
    }
}


function updateStockTitle(ticker, displayName = null) {
    const titleEl = DOM.getElement('stock-title');
    const predTitleEl = DOM.getElement('prediction-title');

    const name = displayName || ticker;
    const tickerDisplay = `(${ticker})`;

    if (titleEl) {
        titleEl.textContent = `${name} ${tickerDisplay}`;
    }

    if (predTitleEl) {
        predTitleEl.textContent = `${name} Forecast`;
    }

    document.title = `${name} - Stock Predictions`;
}


function updateStockChart(data, predictionData) {
    const canvas = DOM.getElement('stockChart');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    hideChartLoading();

    if (stockChart) {
        stockChart.destroy();
    }

    const historicalData = data.map(d => ({
        x: d.Date,
        y: d.Close
    }));

    if (historicalData.length > 0) {
        latestHistoricalPrice = historicalData[historicalData.length - 1].y;
    }

    const priceSpan = DOM.getElement('current-price');
    if (priceSpan && latestHistoricalPrice) {
        priceSpan.textContent = FormatUtils.formatPrice(latestHistoricalPrice);
    }

    const config = ChartConfig.createStockChartConfig(historicalData, predictionData.predictions);
    stockChart = new Chart(ctx, config);
}


function updatePredictionInfo(predictionData) {
    const container = DOM.getElement('prediction-value');
    if (!container) return;

    const predictions = predictionData.predictions;

    let html = '<div style="margin-bottom: 12px; font-weight: 500;">5-Day Forecast</div>';

    predictions.forEach(pred => {
        let changeHtml = '';
        if (latestHistoricalPrice !== null && latestHistoricalPrice !== 0) {
            const diff = pred.Close - latestHistoricalPrice;
            const pctDiff = (diff / latestHistoricalPrice) * 100;
            const change = FormatUtils.formatPercentChange(pctDiff);
            changeHtml = `<span class="prediction-change ${change.class}">${change.text}</span>`;
        }

        html += `
            <div class="prediction-item">
                <span class="prediction-date">${FormatUtils.formatDate(pred.Date)}</span>
                <span class="prediction-price">${FormatUtils.formatPrice(pred.Close)}</span>
                ${changeHtml}
            </div>
        `;
    });

    if (predictionData.prediction_history && predictionData.prediction_history.length > 0) {
        html += buildHistoryTable(predictionData.prediction_history);
    }

    container.innerHTML = html;
}


function buildHistoryTable(history) {
    const deduped = {};
    for (const entry of history) {
        if (!deduped[entry.Date] ||
            (entry.timestamp && deduped[entry.Date].timestamp &&
                entry.timestamp > deduped[entry.Date].timestamp)) {
            deduped[entry.Date] = entry;
        }
    }

    const today = new Date();
    const sorted = Object.values(deduped)
        .filter(entry => new Date(entry.Date) <= today)
        .sort((a, b) => a.Date.localeCompare(b.Date))
        .slice(-10);

    if (sorted.length === 0) return '';

    let html = `
        <hr style="border: none; border-top: 1px solid var(--border-light); margin: 20px 0;">
        <div style="font-weight: 500; margin-bottom: 8px;">Past Predictions vs Actual</div>
        <table class="history-table">
            <thead>
                <tr>
                    <th>Date</th>
                    <th>Predicted</th>
                    <th>Actual</th>
                    <th>Error</th>
                </tr>
            </thead>
            <tbody>
    `;

    let prevActual = null;
    for (const entry of sorted) {
        let errorHtml = '-';
        if (entry.actual_close !== null && entry.actual_close !== undefined) {
            const diff = entry.predicted_close - entry.actual_close;
            const pct = (diff / entry.actual_close) * 100;
            const change = FormatUtils.formatPercentChange(pct);
            const errorColor = change.class === 'positive' ? 'negative' : 'positive';
            errorHtml = `<span style="color: var(--${errorColor});">${change.text}</span>`;
        }

        let predChangeHtml = '';
        if (entry.pct_change_from_last !== null && entry.pct_change_from_last !== undefined) {
            const change = FormatUtils.formatPercentChange(entry.pct_change_from_last);
            predChangeHtml = ` <span style="color: var(--${change.class}); font-size: 11px;">${change.text}</span>`;
        }

        let actualChangeHtml = '';
        if (prevActual !== null && entry.actual_close !== null && entry.actual_close !== undefined) {
            const pctVal = ((entry.actual_close - prevActual) / prevActual) * 100;
            const change = FormatUtils.formatPercentChange(pctVal);
            actualChangeHtml = ` <span style="color: var(--${change.class}); font-size: 11px;">${change.text}</span>`;
        }

        html += `
            <tr>
                <td>${entry.Date}</td>
                <td>${FormatUtils.formatPrice(entry.predicted_close)}${predChangeHtml}</td>
                <td>${entry.actual_close !== null ? FormatUtils.formatPrice(entry.actual_close) : '-'}${actualChangeHtml}</td>
                <td>${errorHtml}</td>
            </tr>
        `;

        if (entry.actual_close !== null && entry.actual_close !== undefined) {
            prevActual = entry.actual_close;
        }
    }

    html += '</tbody></table>';
    return html;
}


function searchStock(ticker) {
    if (ticker && ticker.trim()) {
        loadStockData(ticker.trim().toUpperCase());
    }
}


document.addEventListener('DOMContentLoaded', () => {
    loadStockData();

    const searchInput = DOM.getElement('ticker-search');
    const goBtn = DOM.getElement('go-stock-page');

    if (goBtn) {
        goBtn.addEventListener('click', () => {
            const ticker = searchInput?.value.trim();
            if (ticker) {
                searchStock(ticker);
                searchInput.value = '';
            }
        });
    }

    if (searchInput) {
        searchInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                const ticker = searchInput.value.trim();
                if (ticker) {
                    searchStock(ticker);
                    searchInput.value = '';
                }
            }
        });
    }

    document.querySelectorAll('#time-filters .time-button').forEach(button => {
        button.addEventListener('click', (e) => {
            document.querySelectorAll('#time-filters .time-button').forEach(b => {
                b.classList.remove('active');
            });
            e.target.classList.add('active');

            loadStockData(currentTicker);
        });
    });
});
