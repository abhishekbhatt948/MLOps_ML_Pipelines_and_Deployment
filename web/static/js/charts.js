let churnChartInstance = null;

function renderChurnChart(churnProb) {
    const canvas = document.getElementById("churnChart");

    if (!canvas) {
        console.warn("Churn chart canvas not found");
        return;
    }

    const ctx = canvas.getContext("2d");

    if (churnChartInstance) {
        churnChartInstance.destroy();
    }

    const churnPercent = Number((churnProb * 100).toFixed(2));
    const retainPercent = Number(((1 - churnProb) * 100).toFixed(2));

    churnChartInstance = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["Churn Probability", "Retention Probability"],
            datasets: [{
                data: [churnPercent, retainPercent],
                backgroundColor: ["#dc3545", "#198754"],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: "bottom"
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            return `${context.label}: ${context.raw}%`;
                        }
                    }
                }
            }
        }
    });
}
