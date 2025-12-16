document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('uploadForm');
    const fileInput = document.getElementById('fileInput');
    const dropArea = document.getElementById('dropArea');
    const previewContainer = document.getElementById('previewContainer');
    const submitBtn = document.getElementById('submitBtn');

    const loading = document.getElementById('loading');
    const resultCard = document.getElementById('resultCard');
    const errorCard = document.getElementById('errorCard');

    // UI Elements for Data
    const resultLabel = document.getElementById('resultLabel');
    const confidenceBar = document.getElementById('confidenceBar');
    const confidenceValue = document.getElementById('confidenceValue');
    const videoStats = document.getElementById('videoStats');
    const framesAnalyzed = document.getElementById('framesAnalyzed');
    const avgFake = document.getElementById('avgFake');
    const avgReal = document.getElementById('avgReal');
    const errorMessage = document.getElementById('errorMessage');

    // Drag and drop effects
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, unhighlight, false);
    });

    function highlight(e) {
        dropArea.classList.add('dragover');
    }

    function unhighlight(e) {
        dropArea.classList.remove('dragover');
    }

    dropArea.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        fileInput.files = files;
        handleFiles(files);
    }

    fileInput.addEventListener('change', function () {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            const file = files[0];
            const reader = new FileReader();

            // Show filename
            dropArea.querySelector('.file-msg').textContent = file.name;

            // Preview if image
            if (file.type.startsWith('image/')) {
                reader.onload = function (e) {
                    previewContainer.innerHTML = `<img src="${e.target.result}" class="preview-img">`;
                    previewContainer.classList.remove('hidden');
                }
                reader.readAsDataURL(file);
            } else if (file.type.startsWith('video/')) {
                previewContainer.innerHTML = '<div style="text-align:center; margin-top:1rem;">🎥 Video selected</div>';
                previewContainer.classList.remove('hidden');
            } else {
                previewContainer.classList.add('hidden');
            }
        }
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        if (!fileInput.files.length) return;

        // Reset UI
        resultCard.classList.add('hidden');
        errorCard.classList.add('hidden');
        loading.classList.remove('hidden');
        submitBtn.disabled = true;

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || 'Something went wrong');
            }

            displayResults(data);
        } catch (err) {
            showError(err.message);
        } finally {
            loading.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });

    function displayResults(data) {
        // Label
        resultLabel.textContent = data.label;
        resultLabel.className = 'badge ' + (data.label.toLowerCase() === 'fake' ? 'fake' : 'real');

        // Confidence
        const confidencePct = (data.confidence * 100).toFixed(1) + '%';
        confidenceBar.style.width = confidencePct;
        confidenceValue.textContent = confidencePct;

        // Video Stats
        if (data.type === 'video') {
            videoStats.classList.remove('hidden');
            framesAnalyzed.textContent = data.frames_analyzed;
            avgFake.textContent = (data.avg_fake_prob * 100).toFixed(1) + '%';
            avgReal.textContent = (data.avg_real_prob * 100).toFixed(1) + '%';
        } else {
            videoStats.classList.add('hidden');
        }

        resultCard.classList.remove('hidden');
    }

    function showError(msg) {
        errorMessage.textContent = msg;
        errorCard.classList.remove('hidden');
    }
});
