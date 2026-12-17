
'use strict';

const $ = (id) => document.getElementById(id);

let history = [];
let imageData = null;
let imageFileName = '';
let recorder = null;
let audioChunks = [];
let cameraStream = null;
let lastAnswer = '';
let conversationId = null;
let isSending = false;

const MAX_IMAGE_SIZE = 5 * 1024 * 1024;

/* BASIC HELPERS */

function scrollToBottom() {
    const messages = $('messages');
    messages.scrollTop = messages.scrollHeight;
}

function setStatus(text, state) {
    $('status').textContent = text;
    $('statusDot').className = `connection-dot ${state}`;
}

/* HEALTH CHECK */

async function checkHealth() {
    try {
        const response = await fetch('/api/health');

        if (!response.ok) {
            throw new Error('Health check failed');
        }

        const data = await response.json();

        if (data.configured) {
            setStatus('Connected', 'online');
        } else {
            setStatus('API keys need configuration', 'offline');
        }
    } catch {
        setStatus('Server offline', 'offline');
    }
}

/* MARKDOWN */

function renderMarkdown(markdown) {
    const source = String(markdown ?? '');

    if (!window.marked || !window.DOMPurify) {
        const escaped = source
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');

        return escaped.replace(/\n/g, '<br>');
    }

    const normalized = source
        .replace(/\\\*/g, '*')
        .replace(/\\_/g, '_')
        .replace(/\\#/g, '#')
        .replace(/\\\|/g, '|');

    const html = window.marked.parse(normalized, {
        gfm: true,
        breaks: true
    });

    return window.DOMPurify.sanitize(html, {
        USE_PROFILES: { html: true }
    });
}

/* MESSAGE CREATION */

function hideWelcome() {
    $('welcome')?.remove();
}

function addMessage(text, role = 'assistant', attachedImage = null) {
    hideWelcome();

    const row = document.createElement('div');
    row.className =
        `message-row ${role === 'user' ? 'user-row' : 'assistant-row'}`;

    if (role !== 'user') {
        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.textContent = '✚';
        row.appendChild(avatar);
    }

    const content = document.createElement('div');
    content.className = 'message-content';

    const author = document.createElement('div');
    author.className = 'message-author';
    author.textContent =
        role === 'user' ? 'You' : 'Chandu MediGuide Agent';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';

    if (role === 'user') {
        if (text) {
            const messageText = document.createElement('div');
            messageText.textContent = text;
            bubble.appendChild(messageText);
        }

        if (attachedImage) {
            const image = document.createElement('img');
            image.className = 'user-image';
            image.src = attachedImage;
            image.alt = 'Uploaded image';
            bubble.appendChild(image);
        }
    } else {
        bubble.innerHTML = renderMarkdown(text);
    }

    content.appendChild(author);
    content.appendChild(bubble);

    row.appendChild(content);
    $('messages').appendChild(row);

    scrollToBottom();

    return { row, bubble };
}

/* SOURCES */

function makeSources(sources, markdown) {
    if (!Array.isArray(sources) || !sources.length) {
        return null;
    }

    const hasHeading =
        /^\s{0,3}#{1,6}\s*(sources|references|citations)\b/im.test(markdown);

    if (hasHeading) {
        return null;
    }

    const container = document.createElement('div');
    container.className = 'sources';

    const title = document.createElement('strong');
    title.textContent = 'Sources: ';
    container.appendChild(title);

    sources.slice(0, 8).forEach((source, index) => {
        if (index > 0) {
            container.appendChild(document.createTextNode(' · '));
        }

        if (source.type === 'pdf') {
            const span = document.createElement('span');
            span.textContent = `PDF page ${source.page ?? '—'}`;
            container.appendChild(span);
        } else if (source.url) {
            const link = document.createElement('a');
            link.href = source.url;
            link.textContent = source.title || source.url;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            container.appendChild(link);
        }
    });

    return container;
}

/* IMAGE PROCESSING
   Both uploaded images and camera photos use this function.
*/

function processImage(file) {
    return new Promise((resolve, reject) => {
        if (!file) {
            reject(new Error('No image selected.'));
            return;
        }

        const supported = [
            'image/jpeg',
            'image/png',
            'image/webp'
        ];

        if (!supported.includes(file.type)) {
            reject(new Error('Choose a JPEG, PNG, or WebP image.'));
            return;
        }

        const reader = new FileReader();

        reader.onerror = () => {
            reject(new Error('Unable to read the image.'));
        };

        reader.onload = () => {
            const source = new Image();

            source.onerror = () => {
                reject(new Error('The selected image is invalid.'));
            };

            source.onload = () => {
                const MAX_DIMENSION = 1600;

                const scale = Math.min(
                    1,
                    MAX_DIMENSION / Math.max(
                        source.naturalWidth,
                        source.naturalHeight
                    )
                );

                const width = Math.max(
                    1,
                    Math.round(source.naturalWidth * scale)
                );

                const height = Math.max(
                    1,
                    Math.round(source.naturalHeight * scale)
                );

                const canvas = document.createElement('canvas');

                canvas.width = width;
                canvas.height = height;

                const context = canvas.getContext('2d');

                if (!context) {
                    reject(new Error('Could not process the image.'));
                    return;
                }

                context.fillStyle = '#ffffff';
                context.fillRect(0, 0, width, height);

                context.drawImage(source, 0, 0, width, height);

                // Convert all accepted formats to JPEG.
                const result = canvas.toDataURL('image/jpeg', 0.85);

                // Base64 payload size is approximately 4/3 of binary size.
                const estimatedBytes =
                    Math.ceil((result.length - result.indexOf(',') - 1) * 0.75);

                if (estimatedBytes > MAX_IMAGE_SIZE) {
                    reject(new Error(
                        'Processed image is still too large. Choose a smaller image.'
                    ));
                    return;
                }

                resolve({
                    data: result,
                    name: file.name || 'camera-photo.jpg',
                    size: estimatedBytes,
                    width,
                    height
                });
            };

            source.src = reader.result;
        };

        reader.readAsDataURL(file);
    });
}

async function setImage(file) {
    try {
        const processed = await processImage(file);

        imageData = processed.data;
        imageFileName = processed.name;

        $('thumbnail').src = imageData;
        $('attachmentName').textContent = imageFileName;

        const sizeKB = Math.max(
            1,
            Math.round(processed.size / 1024)
        );

        $('attachmentSize').textContent =
            `${sizeKB} KB · ${processed.width} × ${processed.height}`;

        $('preview').hidden = false;

    } catch (error) {
        alert(error.message);
        clearImage();
    }
}

function clearImage() {
    imageData = null;
    imageFileName = '';

    $('preview').hidden = true;
    $('thumbnail').removeAttribute('src');
    $('image').value = '';
}

$('image').addEventListener('change', async (event) => {
    const file = event.target.files?.[0];

    if (file) {
        await setImage(file);
    }
});

$('remove').addEventListener('click', clearImage);

/* TEXTAREA */

function resizeTextarea() {
    const textarea = $('message');

    textarea.style.height = 'auto';

    textarea.style.height =
        `${Math.min(textarea.scrollHeight, 150)}px`;
}

$('message').addEventListener('input', resizeTextarea);

/* CHAT REQUEST */

async function sendMessage(messageOverride = null) {
    if (isSending) return;

    const message =
        (messageOverride ?? $('message').value).trim();

    if (!message && !imageData) return;

    isSending = true;

    const previousHistory = history.slice(-10);
    const currentImage = imageData;

    addMessage(message, 'user', currentImage);

    $('message').value = '';
    resizeTextarea();

    $('send').disabled = true;

    const pending = addTypingIndicator();

    try {
        const headers = {
            'Content-Type': 'application/json'
        };

        if (conversationId) {
            headers['X-Conversation-ID'] = conversationId;
        }

        /*
          Preserve the existing backend contract:
          message, history, image_data.
        */

        const response = await fetch('/api/chat', {
            method: 'POST',
            headers,
            body: JSON.stringify({
                message: message || 'Please analyze the attached image.',
                history: previousHistory,
                image_data: currentImage
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || 'The request could not be completed.'
            );
        }

        const answer =
            data.answer || 'No answer was returned.';

        pending.bubble.innerHTML = renderMarkdown(answer);

        const sourceBlock = makeSources(
            data.sources || [],
            answer
        );

        if (sourceBlock) {
            pending.bubble.appendChild(sourceBlock);
        }

        lastAnswer = answer;

        if (data.conversation_id) {
            conversationId = data.conversation_id;
        }

        history.push(
            { role: 'user', content: message },
            { role: 'assistant', content: answer }
        );

        history = history.slice(-10);

        clearImage();

    } catch (error) {
        pending.bubble.textContent =
            `Unable to get a response: ${error.message}`;

    } finally {
        isSending = false;
        $('send').disabled = false;
        $('message').focus();
        scrollToBottom();
    }
}

function addTypingIndicator() {
    const message = addMessage('', 'assistant');

    message.bubble.innerHTML = `
        <div class="typing-indicator">
            <span></span>
            <span></span>
            <span></span>
        </div>
    `;

    return message;
}

/* ENTER / SHIFT + ENTER */

$('chatForm').addEventListener('submit', (event) => {
    event.preventDefault();
    sendMessage();
});

$('message').addEventListener('keydown', (event) => {
    if (
        event.key === 'Enter' &&
        !event.shiftKey &&
        !event.isComposing
    ) {
        event.preventDefault();
        sendMessage();
    }
});

/* QUICK ACTIONS */

$('messages').addEventListener('click', (event) => {
    const button = event.target.closest('[data-prompt]');

    if (button) {
        sendMessage(button.dataset.prompt);
    }
});

/* NEW CHAT */

function startNewChat() {
    history = [];
    conversationId = null;
    lastAnswer = '';

    $('messages').innerHTML = `
        <div class="welcome" id="welcome">
            <div class="welcome-heading">
                <div class="welcome-icon">✚</div>
                <div class="welcome-eyebrow">
                    YOUR PERSONAL MEDICAL AI ASSISTANT
                </div>
                <h1>
                    Understand your health.
                    <span>Make informed decisions.</span>
                </h1>
                <p>
                    Ask medical questions, explore health concepts,
                    understand symptoms, or share an image for analysis.
                </p>
            </div>

            <div class="welcome-section-title">
                <span>What would you like to explore?</span>
                <span class="section-caption">QUICK START</span>
            </div>

            <div class="action-grid">
                <button class="action-card" data-prompt="Explain common causes of headaches, their symptoms, and when medical attention is necessary.">
                    <span class="action-icon purple">✧</span>
                    <span class="action-title">Understand symptoms</span>
                    <span class="action-description">Explore possible causes and warning signs.</span>
                    <span class="action-arrow">↗</span>
                </button>

                <button class="action-card" data-prompt="Explain how blood pressure is measured and interpreted.">
                    <span class="action-icon blue">⌁</span>
                    <span class="action-title">Understand reports</span>
                    <span class="action-description">Learn about health measurements and reports.</span>
                    <span class="action-arrow">↗</span>
                </button>

                <button class="action-card" data-prompt="What information should I prepare before visiting a doctor?">
                    <span class="action-icon green">＋</span>
                    <span class="action-title">Doctor preparation</span>
                    <span class="action-description">Prepare questions for your consultation.</span>
                    <span class="action-arrow">↗</span>
                </button>

                <button class="action-card" data-prompt="Explain how medical image analysis works and what its limitations are.">
                    <span class="action-icon orange">▧</span>
                    <span class="action-title">Medical image help</span>
                    <span class="action-description">Share an image for visual information.</span>
                    <span class="action-arrow">↗</span>
                </button>
            </div>

            <div class="welcome-tip">
                <span class="tip-icon">✦</span>
                <div>
                    <strong>Tip</strong>
                    <span>You can attach an image, take a camera photo, or speak your question.</span>
                </div>
            </div>
        </div>
    `;

    clearImage();

    $('message').value = '';
    $('message').focus();
}

$('newChat').addEventListener('click', startNewChat);
$('newChatButton').addEventListener('click', startNewChat);

/* MOBILE SIDEBAR */

$('mobileMenu').addEventListener('click', () => {
    $('sidebar').classList.toggle('open');
});

$('messages').addEventListener('click', () => {
    $('sidebar').classList.remove('open');
});

/* CAMERA */

$('camera').addEventListener('click', async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
        alert('Camera access is not supported by this browser.');
        return;
    }

    try {
        cameraStream =
            await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    facingMode: { ideal: 'environment' },
                    width: { ideal: 1920 },
                    height: { ideal: 1080 }
                }
            });

        $('video').srcObject = cameraStream;

        $('cameraContainer').hidden = false;

        await $('video').play();

    } catch (error) {
        closeCamera();
        alert(`Camera unavailable: ${error.message}`);
    }
});

function closeCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
    }

    cameraStream = null;
    $('video').srcObject = null;
    $('cameraContainer').hidden = true;
}

$('closeCamera').addEventListener('click', closeCamera);

$('cameraContainer').addEventListener('click', (event) => {
    if (event.target === $('cameraContainer')) {
        closeCamera();
    }
});

/* CAPTURE -> PROCESS -> PREVIEW -> SEND */

$('snap').addEventListener('click', async () => {
    const video = $('video');
    const canvas = $('canvas');

    if (!video.videoWidth || !video.videoHeight) {
        alert('Camera is not ready yet.');
        return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext('2d');

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    canvas.toBlob(async (blob) => {
        if (!blob) {
            alert('Could not capture the photo.');
            return;
        }

        const file = new File(
            [blob],
            `medical-photo-${Date.now()}.jpg`,
            { type: 'image/jpeg' }
        );

        closeCamera();

        await setImage(file);

    }, 'image/jpeg', 0.90);
});

/* VOICE INPUT */

$('mic').addEventListener('click', async () => {
    if (recorder && recorder.state === 'recording') {
        recorder.stop();
        $('mic').disabled = true;
        return;
    }

    if (!navigator.mediaDevices?.getUserMedia ||
        !window.MediaRecorder) {
        alert('Voice recording is not supported by this browser.');
        return;
    }

    try {
        const stream =
            await navigator.mediaDevices.getUserMedia({
                audio: true
            });

        audioChunks = [];

        recorder = new MediaRecorder(stream);

        recorder.ondataavailable = (event) => {
            if (event.data.size) {
                audioChunks.push(event.data);
            }
        };

        recorder.onstop = async () => {
            stream.getTracks().forEach(track => track.stop());

            const blob = new Blob(audioChunks, {
                type: recorder.mimeType || 'audio/webm'
            });

            const formData = new FormData();

            formData.append('file', blob, 'voice.webm');

            try {
                const response = await fetch('/api/transcribe', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (!response.ok) {
                    throw new Error(
                        result.detail || 'Transcription failed'
                    );
                }

                $('message').value = result.text || '';
                resizeTextarea();
                $('message').focus();

            } catch (error) {
                alert(error.message);

            } finally {
                $('mic').disabled = false;
                $('mic').innerHTML = '<span>♩</span> Voice';
            }
        };

        recorder.start();

        $('mic').innerHTML = '<span>■</span> Stop';

    } catch (error) {
        alert(`Microphone unavailable: ${error.message}`);
    }
});

/* TEXT TO SPEECH */

$('listen').addEventListener('click', async () => {
    if (!lastAnswer) {
        alert('Ask a question first.');
        return;
    }

    $('listen').disabled = true;

    try {
        const response = await fetch('/api/speak', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                text: lastAnswer
            })
        });

        if (!response.ok) {
            throw new Error('Speech generation is unavailable.');
        }

        const audioBlob = await response.blob();

        const audioURL = URL.createObjectURL(audioBlob);
        const audio = new Audio(audioURL);

        audio.onended = () => URL.revokeObjectURL(audioURL);
        audio.onerror = () => URL.revokeObjectURL(audioURL);

        await audio.play();

    } catch (error) {
        alert(error.message);

    } finally {
        $('listen').disabled = false;
    }
});

/* INITIALIZATION */

checkHealth();

setInterval(checkHealth, 30000);
