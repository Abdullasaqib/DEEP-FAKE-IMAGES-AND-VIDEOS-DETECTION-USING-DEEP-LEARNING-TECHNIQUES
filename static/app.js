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

        let badgeClass = 'real';
        if (data.label.toLowerCase().includes('fake') || data.label.toLowerCase().includes('ai')) {
            badgeClass = 'fake';
            if (data.label === 'AI Generated') {
                badgeClass = 'suspicious';
            }
        }

        resultLabel.className = 'badge ' + badgeClass;

        // Confidence Split
        const realBar = document.getElementById('realBar');
        const realValue = document.getElementById('realValue');
        const aiBar = document.getElementById('aiBar');
        const aiValue = document.getElementById('aiValue');

        // Logic to extract probs
        // data.all_probs keys might vary slightly, so we search.
        let fakeProb = 0.0;
        let realProb = 0.0;

        for (const [key, value] of Object.entries(data.all_probs)) {
            if (key.toLowerCase().includes('fake')) {
                fakeProb = value;
            } else if (key.toLowerCase().includes('real')) {
                realProb = value;
            }
        }

        // Normalize if needed, or if one is missing calculate it
        if (realProb === 0.0 && fakeProb !== 0.0) realProb = 1.0 - fakeProb;
        if (fakeProb === 0.0 && realProb !== 0.0) fakeProb = 1.0 - realProb;

        // Display
        realValue.textContent = (realProb * 100).toFixed(1) + '%';
        realBar.style.width = (realProb * 100).toFixed(1) + '%';

        aiValue.textContent = (fakeProb * 100).toFixed(1) + '%';
        aiBar.style.width = (fakeProb * 100).toFixed(1) + '%';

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
