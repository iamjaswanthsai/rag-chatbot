/**
 * RAG Document Search Chatbot — Frontend Application Logic
 * 
 * Handles:
 * - Document upload with drag-and-drop
 * - Chat interface with conversation history
 * - Evaluation dashboard with animated metrics
 * - Real-time document list management
 */

const API_BASE = '';

// ─── State ───────────────────────────────────────────────────────────
let conversationHistory = [];
let isProcessing = false;

// ─── DOM Elements ────────────────────────────────────────────────────
const chatInput = document.getElementById('chatInput');
const sendBtn = document.getElementById('sendBtn');
const chatMessages = document.getElementById('chatMessages');
const welcomeScreen = document.getElementById('welcomeScreen');
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const uploadProgress = document.getElementById('uploadProgress');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const docList = document.getElementById('docList');
const statDocs = document.getElementById('statDocs');
const statChunks = document.getElementById('statChunks');
const tabChat = document.getElementById('tabChat');
const tabEval = document.getElementById('tabEval');
const chatView = document.getElementById('chatView');
const evalView = document.getElementById('evalView');
const runEvalBtn = document.getElementById('runEvalBtn');
const evalSummary = document.getElementById('evalSummary');
const evalResults = document.getElementById('evalResults');
const evalLoading = document.getElementById('evalLoading');
const evalTableBody = document.getElementById('evalTableBody');

// ─── Init ────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    setupChatInput();
    setupFileUpload();
    setupTabs();
    setupEval();
    refreshDocumentList();
});

// ─── Chat Input ──────────────────────────────────────────────────────
function setupChatInput() {
    chatInput.addEventListener('input', () => {
        // Auto-resize
        chatInput.style.height = 'auto';
        chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
        // Enable/disable send
        sendBtn.disabled = !chatInput.value.trim() || isProcessing;
    });

    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (!sendBtn.disabled) sendMessage();
        }
    });

    sendBtn.addEventListener('click', sendMessage);
}

async function sendMessage() {
    const query = chatInput.value.trim();
    if (!query || isProcessing) return;

    // Hide welcome screen
    if (welcomeScreen) welcomeScreen.style.display = 'none';

    // Add user message
    appendMessage('user', query);
    chatInput.value = '';
    chatInput.style.height = 'auto';
    sendBtn.disabled = true;
    isProcessing = true;

    // Show typing indicator
    const typingEl = showTypingIndicator();

    try {
        const response = await fetch(`${API_BASE}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query,
                conversation_history: conversationHistory.slice(-6),
            }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Chat request failed');
        }

        const data = await response.json();

        // Remove typing indicator
        typingEl.remove();

        // Add assistant message with citations
        appendMessage('assistant', data.answer, data.citations, {
            retrieval_time_ms: data.retrieval_time_ms,
            generation_time_ms: data.generation_time_ms,
            total_time_ms: data.total_time_ms,
            chunks_retrieved: data.chunks_retrieved,
            chunks_after_rerank: data.chunks_after_rerank,
        });

        // Update conversation history
        conversationHistory.push({ role: 'user', content: query });
        conversationHistory.push({ role: 'assistant', content: data.answer });

    } catch (err) {
        typingEl.remove();
        appendMessage('assistant', `⚠️ Error: ${err.message}. Make sure the backend is running and documents are indexed.`);
    }

    isProcessing = false;
    sendBtn.disabled = !chatInput.value.trim();
}

function appendMessage(role, content, citations = [], metrics = null) {
    const msg = document.createElement('div');
    msg.className = `message ${role}`;

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = role === 'user' ? 'U' : 'AI';

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    bubble.innerHTML = formatMarkdown(content);

    contentDiv.appendChild(bubble);

    // Add citations for assistant messages
    if (role === 'assistant' && citations.length > 0) {
        const citationsDiv = document.createElement('div');
        citationsDiv.className = 'citations';

        citations.forEach((cite, i) => {
            const card = document.createElement('div');
            card.className = 'citation-card';
            card.onclick = () => {
                const snippet = card.querySelector('.citation-snippet');
                snippet.classList.toggle('expanded');
            };

            const scoreClass = cite.relevance_score >= 0.7 ? 'high' :
                               cite.relevance_score >= 0.4 ? 'mid' : 'low';

            card.innerHTML = `
                <div class="citation-header">
                    <span class="citation-source">📄 ${cite.source_file}</span>
                    ${cite.page_number ? `<span class="citation-page">Page ${cite.page_number}</span>` : ''}
                    <span class="citation-score ${scoreClass}">${(cite.relevance_score * 100).toFixed(0)}%</span>
                </div>
                <div class="citation-snippet">${escapeHtml(cite.snippet)}</div>
            `;
            citationsDiv.appendChild(card);
        });

        contentDiv.appendChild(citationsDiv);
    }

    // Add performance metrics
    if (metrics) {
        const metricsDiv = document.createElement('div');
        metricsDiv.className = 'perf-metrics';
        metricsDiv.innerHTML = `
            <span class="perf-metric">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>
                ${metrics.total_time_ms.toFixed(0)}ms total
            </span>
            <span class="perf-metric">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
                ${metrics.chunks_retrieved} retrieved → ${metrics.chunks_after_rerank} reranked
            </span>
        `;
        contentDiv.appendChild(metricsDiv);
    }

    msg.appendChild(avatar);
    msg.appendChild(contentDiv);
    chatMessages.appendChild(msg);

    // Scroll to bottom
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showTypingIndicator() {
    const msg = document.createElement('div');
    msg.className = 'message assistant';
    msg.innerHTML = `
        <div class="message-avatar">AI</div>
        <div class="message-content">
            <div class="message-bubble">
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
        </div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return msg;
}

// ─── File Upload ─────────────────────────────────────────────────────
function setupFileUpload() {
    dropzone.addEventListener('click', () => fileInput.click());

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('drag-over');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('drag-over');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('drag-over');
        handleFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', (e) => {
        handleFiles(e.target.files);
        fileInput.value = '';
    });
}

async function handleFiles(files) {
    for (const file of files) {
        await uploadFile(file);
    }
    refreshDocumentList();
}

async function uploadFile(file) {
    uploadProgress.style.display = 'block';
    progressFill.style.width = '0%';
    progressText.textContent = `Uploading ${file.name}...`;

    const formData = new FormData();
    formData.append('file', file);

    // Simulate progress
    let progress = 0;
    const progressInterval = setInterval(() => {
        progress = Math.min(progress + Math.random() * 15, 90);
        progressFill.style.width = progress + '%';
    }, 200);

    try {
        const response = await fetch(`${API_BASE}/api/upload`, {
            method: 'POST',
            body: formData,
        });

        clearInterval(progressInterval);

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Upload failed');
        }

        const data = await response.json();
        progressFill.style.width = '100%';
        progressText.textContent = `✅ ${data.message}`;
        progressText.style.color = 'var(--success)';

    } catch (err) {
        clearInterval(progressInterval);
        progressFill.style.width = '100%';
        progressFill.style.background = 'var(--error)';
        progressText.textContent = `❌ ${err.message}`;
        progressText.style.color = 'var(--error)';
    }

    setTimeout(() => {
        uploadProgress.style.display = 'none';
        progressFill.style.background = '';
        progressText.style.color = '';
    }, 3000);
}

async function refreshDocumentList() {
    try {
        const response = await fetch(`${API_BASE}/api/documents`);
        if (!response.ok) return;

        const data = await response.json();

        statDocs.textContent = data.documents.length;
        statChunks.textContent = data.total_chunks;

        if (data.documents.length === 0) {
            docList.innerHTML = '<p class="empty-state">No documents yet</p>';
            return;
        }

        docList.innerHTML = '';
        data.documents.forEach(doc => {
            const item = document.createElement('div');
            item.className = 'doc-item';
            item.innerHTML = `
                <span class="doc-name">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                    </svg>
                    ${escapeHtml(doc)}
                </span>
                <button class="delete-btn" onclick="deleteDocument('${escapeHtml(doc)}')">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                    </svg>
                </button>
            `;
            docList.appendChild(item);
        });

    } catch (err) {
        console.error('Failed to refresh documents:', err);
    }
}

async function deleteDocument(filename) {
    try {
        const response = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(filename)}`, {
            method: 'DELETE',
        });
        if (response.ok) {
            refreshDocumentList();
        }
    } catch (err) {
        console.error('Failed to delete document:', err);
    }
}

// ─── Tabs ────────────────────────────────────────────────────────────
function setupTabs() {
    tabChat.addEventListener('click', () => switchTab('chat'));
    tabEval.addEventListener('click', () => switchTab('eval'));
}

function switchTab(tab) {
    document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));

    if (tab === 'chat') {
        tabChat.classList.add('active');
        chatView.style.display = 'flex';
        evalView.style.display = 'none';
    } else {
        tabEval.classList.add('active');
        chatView.style.display = 'none';
        evalView.style.display = 'block';
    }
}

// ─── Evaluation ──────────────────────────────────────────────────────
function setupEval() {
    runEvalBtn.addEventListener('click', runEvaluation);
}

async function runEvaluation() {
    runEvalBtn.disabled = true;
    evalLoading.style.display = 'flex';
    evalSummary.style.display = 'none';
    evalResults.style.display = 'none';

    try {
        const response = await fetch(`${API_BASE}/api/evaluate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({}),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Evaluation failed');
        }

        const data = await response.json();
        evalLoading.style.display = 'none';
        displayEvalResults(data);

    } catch (err) {
        evalLoading.style.display = 'none';
        alert('Evaluation failed: ' + err.message);
    }

    runEvalBtn.disabled = false;
}

function displayEvalResults(data) {
    evalSummary.style.display = 'grid';
    evalResults.style.display = 'block';

    // Animate metric rings
    animateMetric('metricFaithfulness', data.avg_faithfulness, 'faithfulness');
    animateMetric('metricRelevance', data.avg_relevance, 'relevance');
    animateMetric('metricPrecision', data.avg_retrieval_precision, 'precision');

    // Latency (special case — not a percentage)
    const latencyEl = document.getElementById('metricLatency');
    latencyEl.textContent = data.avg_latency_ms.toFixed(0) + 'ms';

    // Populate table
    evalTableBody.innerHTML = '';
    data.results.forEach((r, i) => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${i + 1}</td>
            <td style="max-width:300px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${escapeHtml(r.question)}">${escapeHtml(r.question)}</td>
            <td><span class="score-badge ${getScoreClass(r.faithfulness_score)}">${(r.faithfulness_score * 100).toFixed(0)}%</span></td>
            <td><span class="score-badge ${getScoreClass(r.relevance_score)}">${(r.relevance_score * 100).toFixed(0)}%</span></td>
            <td><span class="score-badge ${getScoreClass(r.retrieval_precision)}">${(r.retrieval_precision * 100).toFixed(0)}%</span></td>
            <td>${r.latency_ms.toFixed(0)}ms</td>
        `;
        evalTableBody.appendChild(row);
    });
}

function animateMetric(elementId, value, metricName) {
    const el = document.getElementById(elementId);
    el.textContent = (value * 100).toFixed(0) + '%';

    // Animate the SVG ring
    const card = el.closest('.metric-card');
    const progressCircle = card.querySelector('.metric-progress');
    if (progressCircle) {
        const circumference = 2 * Math.PI * 42; // radius = 42
        const offset = circumference * (1 - value);
        progressCircle.style.strokeDasharray = circumference;
        progressCircle.style.strokeDashoffset = circumference;

        // Set color based on score
        const color = value >= 0.7 ? 'var(--success)' :
                      value >= 0.4 ? 'var(--warning)' : 'var(--error)';
        progressCircle.style.stroke = color;

        // Trigger animation
        requestAnimationFrame(() => {
            progressCircle.style.strokeDashoffset = offset;
        });
    }
}

function getScoreClass(score) {
    if (score >= 0.7) return 'high';
    if (score >= 0.4) return 'mid';
    return 'low';
}

// ─── Utilities ───────────────────────────────────────────────────────
function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

function formatMarkdown(text) {
    // Simple markdown formatting
    return text
        // Bold
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        // Italic
        .replace(/\*(.*?)\*/g, '<em>$1</em>')
        // Inline code
        .replace(/`(.*?)`/g, '<code>$1</code>')
        // Headers
        .replace(/^### (.*$)/gm, '<h4>$1</h4>')
        .replace(/^## (.*$)/gm, '<h3>$1</h3>')
        // Unordered lists
        .replace(/^[-•] (.*$)/gm, '<li>$1</li>')
        // Numbered lists
        .replace(/^\d+\. (.*$)/gm, '<li>$1</li>')
        // Line breaks (preserve paragraph structure)
        .replace(/\n\n/g, '</p><p>')
        .replace(/\n/g, '<br>')
        // Wrap in paragraph
        .replace(/^(.*)$/, '<p>$1</p>')
        // Wrap consecutive li elements in ul
        .replace(/(<li>.*<\/li>\s*)+/g, '<ul>$&</ul>');
}

// Make deleteDocument globally accessible
window.deleteDocument = deleteDocument;
