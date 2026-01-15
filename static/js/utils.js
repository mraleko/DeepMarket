const ChartConfig = {
    getColors() {
        return {
            historical: '#137333',
            prediction: '#0b57d0',
            grid: 'rgba(0, 0, 0, 0.06)',
            text: '#6e6e73'
        };
    },

    createStockChartConfig(historicalData, predictionData) {
        const colors = this.getColors();

        let predictionPoints = predictionData.map(d => ({
            x: d.Date,
            y: d.Close
        }));

        // connect prediction line to last historical point
        if (historicalData.length > 0 && predictionPoints.length > 0) {
            predictionPoints = [
                {
                    x: historicalData[historicalData.length - 1].x,
                    y: historicalData[historicalData.length - 1].y
                },
                ...predictionPoints
            ];
        }

        return {
            type: 'line',
            data: {
                datasets: [
                    {
                        label: 'Price',
                        data: historicalData,
                        borderColor: colors.historical,
                        backgroundColor: 'transparent',
                        tension: 0.1,
                        fill: false,
                        pointRadius: 0,
                        pointHoverRadius: 4,
                        borderWidth: 1.5
                    },
                    {
                        label: 'Forecast',
                        data: predictionPoints,
                        borderColor: colors.prediction,
                        backgroundColor: 'transparent',
                        borderDash: [4, 4],
                        tension: 0.1,
                        fill: false,
                        pointRadius: 0,
                        pointHoverRadius: 4,
                        borderWidth: 1.5
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                aspectRatio: 2.5,
                interaction: {
                    intersect: false,
                    mode: 'index'
                },
                plugins: {
                    legend: {
                        display: true,
                        position: 'top',
                        align: 'end',
                        labels: {
                            color: colors.text,
                            usePointStyle: true,
                            pointStyle: 'line',
                            padding: 16,
                            font: {
                                family: "'Inter', sans-serif",
                                size: 12
                            }
                        }
                    },
                    tooltip: {
                        backgroundColor: '#1d1d1f',
                        titleFont: {
                            family: "'Inter', sans-serif",
                            size: 12
                        },
                        bodyFont: {
                            family: "'Inter', sans-serif",
                            size: 12
                        },
                        padding: 10,
                        cornerRadius: 4,
                        callbacks: {
                            label: (context) => {
                                return `${context.dataset.label}: $${context.parsed.y.toFixed(2)}`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        type: 'time',
                        time: {
                            unit: 'day',
                            displayFormats: {
                                day: 'MMM d'
                            }
                        },
                        grid: {
                            color: colors.grid,
                            drawBorder: false
                        },
                        ticks: {
                            color: colors.text,
                            maxRotation: 0,
                            font: {
                                family: "'Inter', sans-serif",
                                size: 11
                            }
                        }
                    },
                    y: {
                        grid: {
                            color: colors.grid,
                            drawBorder: false
                        },
                        ticks: {
                            color: colors.text,
                            callback: (value) => '$' + value.toLocaleString(),
                            font: {
                                family: "'Inter', sans-serif",
                                size: 11
                            }
                        }
                    }
                }
            }
        };
    }
};


const FormatUtils = {
    formatPrice(value, decimals = 2) {
        if (value === null || value === undefined) return '-';
        return '$' + Number(value).toLocaleString(undefined, {
            minimumFractionDigits: decimals,
            maximumFractionDigits: decimals
        });
    },

    formatPercentChange(value) {
        if (value === null || value === undefined) return '';
        const formatted = (value >= 0 ? '+' : '') + value.toFixed(2) + '%';
        const colorClass = value >= 0 ? 'positive' : 'negative';
        return { text: formatted, class: colorClass };
    },

    formatDate(dateStr) {
        const date = new Date(dateStr);
        return date.toLocaleDateString('en-US', {
            month: 'short',
            day: 'numeric',
            year: 'numeric'
        });
    }
};


const API = {
    BASE_URL: '',

    async fetchStockData(ticker, period = '6m') {
        const response = await fetch(
            `${this.BASE_URL}/stock-data/${encodeURIComponent(ticker)}?period=${period}`
        );
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Failed to fetch data');
        }
        return await response.json();
    },

    async fetchPredictions(ticker) {
        const response = await fetch(
            `${this.BASE_URL}/predict/${encodeURIComponent(ticker)}`
        );
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Failed to fetch predictions');
        }
        return await response.json();
    }
};


const DOM = {
    getElement(id) {
        return document.getElementById(id);
    },

    showLoading(element, text = 'Loading') {
        element.innerHTML = `<span class="loading">${text}</span>`;
    },

    showError(element, message) {
        element.innerHTML = `<div style="color: var(--negative);">${message}</div>`;
    }
};

window.ChartConfig = ChartConfig;
window.FormatUtils = FormatUtils;
window.API = API;
window.DOM = DOM;
