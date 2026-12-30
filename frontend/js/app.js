/**
 * MULTI-AGENT CHAT — CLIENT APPLICATION
 */

document.addEventListener('DOMContentLoaded', () => {
  if (window.lucide) {
    window.lucide.createIcons();
  }

  // Application State
  const state = {
    conversations: [],
    currentConversationId: null,
    isGenerating: false,
    documents: [],
    memories: [],
    settings: {
      model: 'llama3.2:latest',
      temperature: 0.2,
      confidence: 0.65,
    }
  };

  const MAX_DOCUMENTS = 30;
  const MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024; // 500 MB

  // DOM Elements
  const elements = {
    sidebar: document.getElementById('sidebar'),
    sidebarCollapseBtn: document.getElementById('sidebar-collapse-btn'),
    sidebarOpenBtn: document.getElementById('sidebar-open-btn'),
    headerNewChatBtn: document.getElementById('header-new-chat-btn'),
    sidebarBackdrop: document.getElementById('sidebar-backdrop'),
    newChatBtn: document.getElementById('new-chat-btn'),
    conversationList: document.getElementById('conversation-list'),
    
    // Chat & Messages
    currentChatTitle: document.getElementById('current-chat-title'),
    welcomeHero: document.getElementById('welcome-hero'),
    messagesList: document.getElementById('messages-list'),
    messagesContainer: document.getElementById('chat-messages-container'),
    agentThinkingCard: document.getElementById('agent-thinking-card'),
    thinkingStepDetail: document.getElementById('thinking-step-detail'),
    
    // Input & Plus Upload
    chatInput: document.getElementById('chat-input'),
    sendBtn: document.getElementById('send-message-btn'),
    inputPlusBtn: document.getElementById('input-plus-upload-btn'),
    directFileInput: document.getElementById('direct-file-input'),
    uploadStatusBar: document.getElementById('upload-status-bar'),
    uploadStatusText: document.getElementById('upload-status-text'),
    
    // Files Manager Header & Modal
    headerFilesBtn: document.getElementById('header-files-btn'),
    headerFileCount: document.getElementById('header-file-count'),
    filesModal: document.getElementById('files-modal'),
    closeFilesModalBtn: document.getElementById('close-files-modal-btn'),
    closeFilesBtn: document.getElementById('close-files-btn'),
    modalFileCountBadge: document.getElementById('modal-file-count-badge'),
    uploadedFilesList: document.getElementById('uploaded-files-list'),
    modalDropzone: document.getElementById('modal-dropzone'),
    modalFileInput: document.getElementById('modal-file-input'),

    // Long-Term Memory Header & Modal
    headerMemoryBtn: document.getElementById('header-memory-btn'),
    headerMemoryCount: document.getElementById('header-memory-count'),
    memoryModal: document.getElementById('memory-modal'),
    closeMemoryModalBtn: document.getElementById('close-memory-modal-btn'),
    closeMemoryBtn: document.getElementById('close-memory-btn'),
    modalMemoryCountBadge: document.getElementById('modal-memory-count-badge'),
    newMemoryInput: document.getElementById('new-memory-input'),
    newMemoryCategory: document.getElementById('new-memory-category'),
    addMemoryBtn: document.getElementById('add-memory-btn'),
    clearAllMemoriesBtn: document.getElementById('clear-all-memories-btn'),
    memoriesItemsList: document.getElementById('memories-items-list'),
    
    // Settings Modal
    settingsModal: document.getElementById('settings-modal'),
    openSettingsBtn: document.getElementById('open-settings-btn'),
    closeSettingsModalBtn: document.getElementById('close-settings-modal-btn'),
    saveSettingsBtn: document.getElementById('save-settings-btn'),
    cfgModelSelect: document.getElementById('cfg-model-select'),
    cfgTemperature: document.getElementById('cfg-temperature'),
    cfgTemperatureVal: document.getElementById('cfg-temperature-val'),
    cfgConfidence: document.getElementById('cfg-confidence'),
    cfgConfidenceVal: document.getElementById('cfg-confidence-val'),
    
    // Status
    statusModelLabel: document.getElementById('status-model-label'),
    llmStatusIndicator: document.getElementById('llm-status-indicator'),
  };

  // Configure Marked
  if (window.marked) {
    marked.setOptions({
      highlight: function(code, lang) {
        if (window.Prism && Prism.languages[lang]) {
          return Prism.highlight(code, Prism.languages[lang], lang);
        }
        return code;
      },
      breaks: true,
      gfm: true
    });
  }

  // Sync Header New Chat (+) Button: hide when sidebar is open, show when sidebar is hidden
  function syncHeaderNewChatBtn() {
    if (!elements.headerNewChatBtn) return;
    const isMobile = window.innerWidth <= 768;
    const isSidebarOpen = isMobile
      ? Boolean(elements.sidebar?.classList.contains('mobile-open'))
      : Boolean(elements.sidebar && !elements.sidebar.classList.contains('collapsed'));

    if (isSidebarOpen) {
      elements.headerNewChatBtn.classList.add('sidebar-open-hidden');
    } else {
      elements.headerNewChatBtn.classList.remove('sidebar-open-hidden');
    }
  }

  // --- INITIALIZATION ---
  initApp();

  function initApp() {
    loadSavedSettings();
    loadConversations();
    setupEventListeners();
    checkHealth();
    fetchDocumentsList();
    fetchMemoriesList();

    // Respect user's explicit preference: only open if user previously opened it
    const isSidebarSavedOpen = localStorage.getItem('sidebar_open') === 'true';
    if (elements.sidebar) {
      if (isSidebarSavedOpen && window.innerWidth > 768) {
        elements.sidebar.classList.remove('collapsed');
      } else {
        elements.sidebar.classList.add('collapsed');
        elements.sidebar.classList.remove('mobile-open');
        elements.sidebarBackdrop?.classList.add('hidden');
      }
      syncHeaderNewChatBtn();
    }

    const savedActiveId = localStorage.getItem('clean_rag_active_conv_id');
    const existing = state.conversations.find(c => c.id === savedActiveId);
    if (existing) {
      selectConversation(existing.id);
    } else if (state.conversations.length > 0) {
      selectConversation(state.conversations[0].id);
    } else {
      createNewConversation();
    }
  }

  // --- HEALTH CHECK ---
  async function checkHealth() {
    try {
      const response = await fetch('/health');
      if (response.ok) {
        const data = await response.json();
        const llmInfo = data.services?.llm;
        if (llmInfo && llmInfo.model_ready) {
          elements.statusModelLabel.textContent = llmInfo.default_model || state.settings.model;
          elements.llmStatusIndicator.querySelector('.status-dot').className = 'status-dot online';
        } else {
          elements.llmStatusIndicator.querySelector('.status-dot').className = 'status-dot';
        }
      }
    } catch (e) {
      elements.llmStatusIndicator.querySelector('.status-dot').className = 'status-dot';
    }
  }

  // --- DOCUMENT MANAGEMENT (Fetch, Upload, Delete) ---
  async function fetchDocumentsList() {
    try {
      const res = await fetch('/documents');
      if (res.ok) {
        const data = await res.json();
        state.documents = data.documents || [];
        renderFilesBadge();
        renderUploadedFilesList();
      }
    } catch (e) {
      console.warn('Failed to fetch documents:', e);
    }
  }

  function renderFilesBadge() {
    const count = state.documents.length;
    if (elements.headerFileCount) {
      elements.headerFileCount.textContent = count;
    }
    if (elements.modalFileCountBadge) {
      elements.modalFileCountBadge.textContent = `${count} / ${MAX_DOCUMENTS} files`;
    }
  }

  function renderUploadedFilesList() {
    if (!elements.uploadedFilesList) return;
    elements.uploadedFilesList.innerHTML = '';

    if (state.documents.length === 0) {
      elements.uploadedFilesList.innerHTML = `
        <div class="empty-files-hint">
          <p>No documents uploaded yet.</p>
          <span style="font-size: 11px; opacity: 0.7;">Upload up to 30 files (max 500 MB each) to enable RAG retrieval.</span>
        </div>
      `;
      return;
    }

    state.documents.forEach(doc => {
      const row = document.createElement('div');
      row.className = 'file-row-card';
      row.innerHTML = `
        <div class="file-row-left">
          <div class="file-row-meta">
            <span class="file-row-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
            <span class="file-row-sub">${formatBytes(doc.size || 0)} • ${doc.chunks || 0} chunks</span>
          </div>
        </div>
        <button class="btn-file-delete" data-filename="${escapeHtml(doc.filename)}" title="Delete document">
          <i data-lucide="trash-2"></i>
        </button>
      `;

      // Delete action
      const delBtn = row.querySelector('.btn-file-delete');
      delBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const filename = delBtn.getAttribute('data-filename');
        if (confirm(`Delete "${filename}" and remove it from the knowledge base?`)) {
          await deleteDocumentFile(filename);
        }
      });

      elements.uploadedFilesList.appendChild(row);
    });

    if (window.lucide) window.lucide.createIcons();
  }

  async function uploadFileDirectly(file) {
    if (!file) return;

    // 1. Check max documents limit
    const isNew = !state.documents.some(d => d.filename === file.name);
    if (state.documents.length >= MAX_DOCUMENTS && isNew) {
      alert(`Storage limit reached: Maximum of ${MAX_DOCUMENTS} documents allowed. Please delete an existing file first.`);
      return;
    }

    // 2. Check 500 MB file size limit
    if (file.size > MAX_FILE_SIZE_BYTES) {
      alert(`File "${file.name}" (${formatBytes(file.size)}) exceeds the maximum allowed size of 500 MB.`);
      return;
    }

    elements.uploadStatusBar?.classList.remove('hidden');
    if (elements.uploadStatusText) {
      elements.uploadStatusText.textContent = `Indexing "${file.name}"...`;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/documents/upload', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Upload failed');
      }

      await fetchDocumentsList();
      if (elements.uploadStatusText) {
        elements.uploadStatusText.textContent = `✓ Indexed "${file.name}"`;
      }
      setTimeout(() => {
        elements.uploadStatusBar?.classList.add('hidden');
      }, 2500);
    } catch (err) {
      alert(`Error uploading file: ${err.message}`);
      elements.uploadStatusBar?.classList.add('hidden');
    }
  }

  async function deleteDocumentFile(filename) {
    try {
      const res = await fetch(`/documents/${encodeURIComponent(filename)}`, {
        method: 'DELETE'
      });
      if (res.ok) {
        await fetchDocumentsList();
      } else {
        const err = await res.json();
        alert(`Failed to delete file: ${err.detail}`);
      }
    } catch (e) {
      alert(`Delete error: ${e.message}`);
    }
  }

  // --- LONG-TERM MEMORY MANAGEMENT ---
  async function fetchMemoriesList() {
    try {
      const res = await fetch('/memory');
      if (res.ok) {
        const data = await res.json();
        state.memories = data.memories || [];
        renderMemoryBadge();
        renderMemoriesList();
      }
    } catch (e) {
      console.warn('Failed to fetch memories:', e);
    }
  }

  function renderMemoryBadge() {
    const count = state.memories.length;
    if (elements.headerMemoryCount) {
      elements.headerMemoryCount.textContent = count;
    }
    if (elements.modalMemoryCountBadge) {
      elements.modalMemoryCountBadge.textContent = `${count} memories`;
    }
  }

  function renderMemoriesList() {
    if (!elements.memoriesItemsList) return;
    elements.memoriesItemsList.innerHTML = '';

    if (state.memories.length === 0) {
      elements.memoriesItemsList.innerHTML = `
        <div class="empty-files-hint">
          <p>No long-term memories stored yet.</p>
          <span style="font-size: 11px; opacity: 0.7;">The chatbot automatically learns facts and preferences, or you can add them above.</span>
        </div>
      `;
      return;
    }

    state.memories.forEach(mem => {
      const row = document.createElement('div');
      row.className = 'memory-row-card';
      const catClass = `memory-cat-${mem.category || 'general'}`;
      const dateStr = mem.created_at ? new Date(mem.created_at).toLocaleDateString() : '';

      row.innerHTML = `
        <div class="memory-row-left">
          <span class="memory-category-tag ${catClass}">${escapeHtml(mem.category || 'general')}</span>
          <span class="memory-content-text">${escapeHtml(mem.content)}</span>
          <span class="memory-meta-sub">${dateStr ? `Added ${dateStr}` : ''}</span>
        </div>
        <button class="btn-memory-delete" data-id="${escapeHtml(mem.id)}" title="Delete memory">
          <i data-lucide="trash-2"></i>
        </button>
      `;

      const delBtn = row.querySelector('.btn-memory-delete');
      delBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const memId = delBtn.getAttribute('data-id');
        await deleteMemoryItem(memId);
      });

      elements.memoriesItemsList.appendChild(row);
    });

    if (window.lucide) window.lucide.createIcons();
  }

  async function addMemoryItem() {
    const text = elements.newMemoryInput?.value.trim();
    if (!text) return;
    const cat = elements.newMemoryCategory?.value || 'preference';

    try {
      const res = await fetch('/memory', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: text, category: cat })
      });
      if (res.ok) {
        elements.newMemoryInput.value = '';
        await fetchMemoriesList();
      } else {
        const err = await res.json();
        alert(`Failed to add memory: ${err.detail}`);
      }
    } catch (e) {
      alert(`Error: ${e.message}`);
    }
  }

  async function deleteMemoryItem(memId) {
    try {
      const res = await fetch(`/memory/${encodeURIComponent(memId)}`, {
        method: 'DELETE'
      });
      if (res.ok) {
        await fetchMemoriesList();
      }
    } catch (e) {
      console.error('Failed to delete memory:', e);
    }
  }

  async function clearAllMemories() {
    if (!confirm('Are you sure you want to clear all long-term memories?')) return;
    try {
      const res = await fetch('/memory', { method: 'DELETE' });
      if (res.ok) {
        await fetchMemoriesList();
      }
    } catch (e) {
      console.error('Failed to clear memories:', e);
    }
  }

  // --- EVENT LISTENERS ---
  function setupEventListeners() {
    // Sidebar toggle
    function toggleSidebar() {
      if (window.innerWidth <= 768) {
        const isOpen = elements.sidebar.classList.toggle('mobile-open');
        elements.sidebarBackdrop?.classList.toggle('hidden', !isOpen);
      } else {
        const isCollapsed = elements.sidebar.classList.toggle('collapsed');
        localStorage.setItem('sidebar_open', !isCollapsed ? 'true' : 'false');
      }
      syncHeaderNewChatBtn();
    }

    function closeSidebar() {
      if (elements.sidebar) {
        elements.sidebar.classList.add('collapsed');
        elements.sidebar.classList.remove('mobile-open');
        elements.sidebarBackdrop?.classList.add('hidden');
        localStorage.setItem('sidebar_open', 'false');
        syncHeaderNewChatBtn();
      }
    }

    elements.sidebarCollapseBtn?.addEventListener('click', closeSidebar);
    elements.sidebarOpenBtn?.addEventListener('click', toggleSidebar);
    elements.sidebarBackdrop?.addEventListener('click', closeSidebar);
    window.addEventListener('resize', syncHeaderNewChatBtn);

    document.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        toggleSidebar();
      }
    });

    // Expose startNewChat globally for reliable inline and programmatic triggering
    window.startNewChat = function() {
      createNewConversation();
      elements.chatInput?.focus();
      if (window.innerWidth <= 768) {
        closeSidebar();
      }
    };

    // New Chat (Sidebar & Header)
    elements.newChatBtn?.addEventListener('click', (e) => {
      e?.preventDefault();
      window.startNewChat();
    });

    elements.headerNewChatBtn?.addEventListener('click', (e) => {
      e?.preventDefault();
      window.startNewChat();
    });

    // Plus Upload Button on Input Box
    elements.inputPlusBtn?.addEventListener('click', () => {
      elements.directFileInput?.click();
    });

    elements.directFileInput?.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        uploadFileDirectly(e.target.files[0]);
        e.target.value = '';
      }
    });

    // Files Button in Header
    elements.headerFilesBtn?.addEventListener('click', () => {
      fetchDocumentsList();
      openModal(elements.filesModal);
    });

    elements.closeFilesModalBtn?.addEventListener('click', () => closeModal(elements.filesModal));
    elements.closeFilesBtn?.addEventListener('click', () => closeModal(elements.filesModal));

    // Memory Button in Header
    elements.headerMemoryBtn?.addEventListener('click', () => {
      fetchMemoriesList();
      openModal(elements.memoryModal);
    });

    elements.closeMemoryModalBtn?.addEventListener('click', () => closeModal(elements.memoryModal));
    elements.closeMemoryBtn?.addEventListener('click', () => closeModal(elements.memoryModal));
    elements.addMemoryBtn?.addEventListener('click', addMemoryItem);
    elements.newMemoryInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        addMemoryItem();
      }
    });
    elements.clearAllMemoriesBtn?.addEventListener('click', clearAllMemories);

    // Modal Dropzone
    elements.modalDropzone?.addEventListener('click', () => {
      elements.modalFileInput?.click();
    });

    elements.modalFileInput?.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        uploadFileDirectly(e.target.files[0]);
        e.target.value = '';
      }
    });

    // Chat input auto-expand
    const updateSendBtnState = () => {
      autoResizeTextarea(elements.chatInput);
      const hasText = elements.chatInput && elements.chatInput.value.trim().length > 0;
      if (elements.sendBtn) {
        elements.sendBtn.disabled = !hasText || state.isGenerating;
      }
    };
    elements.chatInput?.addEventListener('input', updateSendBtnState);
    elements.chatInput?.addEventListener('keyup', updateSendBtnState);
    elements.chatInput?.addEventListener('change', updateSendBtnState);

    elements.chatInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    elements.sendBtn?.addEventListener('click', (e) => {
      e.preventDefault();
      sendMessage();
    });

    // Settings Modal
    elements.openSettingsBtn?.addEventListener('click', () => openModal(elements.settingsModal));
    elements.closeSettingsModalBtn?.addEventListener('click', () => closeModal(elements.settingsModal));

    bindSlider(elements.cfgTemperature, elements.cfgTemperatureVal);
    bindSlider(elements.cfgConfidence, elements.cfgConfidenceVal);

    elements.saveSettingsBtn?.addEventListener('click', () => {
      state.settings.model = elements.cfgModelSelect.value;
      state.settings.temperature = parseFloat(elements.cfgTemperature.value);
      state.settings.confidence = parseFloat(elements.cfgConfidence.value);
      localStorage.setItem('clean_rag_settings', JSON.stringify(state.settings));
      closeModal(elements.settingsModal);
    });

    // Dismiss chat options menu on outside click
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.conversation-actions')) {
        document.querySelectorAll('.chat-options-menu').forEach(m => m.classList.add('hidden'));
      }
    });
  }

  function bindSlider(slider, display) {
    if (!slider || !display) return;
    slider.addEventListener('input', () => {
      display.textContent = slider.value;
    });
  }

  function autoResizeTextarea(textarea) {
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 140) + 'px';
  }

  function openModal(modal) {
    modal.classList.remove('hidden');
    if (window.lucide) window.lucide.createIcons();
  }

  function closeModal(modal) {
    modal.classList.add('hidden');
  }

  function formatBytes(bytes) {
    if (!bytes || bytes === 0) return '0 B';
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1048576).toFixed(1) + ' MB';
  }

  // --- CONVERSATION MANAGEMENT ---
  function createNewConversation() {
    const newId = 'conv_' + Date.now().toString(36);
    const newConv = {
      id: newId,
      title: 'New chat',
      createdAt: new Date().toISOString(),
      messages: []
    };
    state.conversations.unshift(newConv);
    saveConversations();
    selectConversation(newId);
  }

  function selectConversation(id) {
    state.currentConversationId = id;
    localStorage.setItem('clean_rag_active_conv_id', id);
    const conv = getCurrentConversation();
    if (conv) {
      elements.currentChatTitle.textContent = conv.title;
      renderConversationsList();
      renderMessages();
      if (window.innerWidth <= 768) {
        elements.sidebar.classList.remove('mobile-open');
        elements.sidebarBackdrop?.classList.add('hidden');
        syncHeaderNewChatBtn();
      }
    }
  }

  function getCurrentConversation() {
    return state.conversations.find(c => c.id === state.currentConversationId);
  }

  function saveConversations() {
    localStorage.setItem('clean_rag_conversations', JSON.stringify(state.conversations));
    renderConversationsList();
  }

  function loadConversations() {
    const saved = localStorage.getItem('clean_rag_conversations');
    if (saved) {
      try {
        state.conversations = JSON.parse(saved);
      } catch (e) {
        state.conversations = [];
      }
    }
  }

  function loadSavedSettings() {
    const saved = localStorage.getItem('clean_rag_settings');
    if (saved) {
      try {
        state.settings = { ...state.settings, ...JSON.parse(saved) };
      } catch (e) {}
    }
  }

  function deleteConversation(id) {
    const idx = state.conversations.findIndex(c => c.id === id);
    if (idx === -1) return;

    state.conversations.splice(idx, 1);
    localStorage.setItem('clean_rag_conversations', JSON.stringify(state.conversations));

    if (state.currentConversationId === id) {
      if (state.conversations.length > 0) {
        const nextId = state.conversations[Math.min(idx, state.conversations.length - 1)].id;
        selectConversation(nextId);
      } else {
        createNewConversation();
      }
    } else {
      renderConversationsList();
    }
  }

  function renderConversationsList() {
    elements.conversationList.innerHTML = '';
    state.conversations.forEach(conv => {
      const item = document.createElement('div');
      item.className = `conversation-item ${conv.id === state.currentConversationId ? 'active' : ''}`;
      item.setAttribute('data-id', conv.id);
      item.innerHTML = `
        <span class="conversation-title" title="${escapeHtml(conv.title)}">${escapeHtml(conv.title)}</span>
        <div class="conversation-actions">
          <button class="btn-chat-delete-icon" title="Delete chat" type="button" data-id="${conv.id}">
            <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>
          </button>
        </div>
      `;

      item.addEventListener('click', (e) => {
        if (e.target.closest('.conversation-actions')) return;
        selectConversation(conv.id);
      });

      const delBtn = item.querySelector('.btn-chat-delete-icon');
      delBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteConversation(conv.id);
      });

      elements.conversationList.appendChild(item);
    });

    if (window.lucide) window.lucide.createIcons();
  }

  // --- MESSAGES RENDERING ---
  function deleteMessage(index) {
    if (state.isGenerating) return;
    const conv = getCurrentConversation();
    if (!conv || index < 0 || index >= conv.messages.length) return;

    // Save exact scroll position before deletion
    const container = elements.messagesContainer;
    const prevScrollTop = container ? container.scrollTop : 0;

    const targetMsg = conv.messages[index];
    if (targetMsg.role === 'user') {
      // If user deletes their question, remove the question and its corresponding assistant response if present
      if (index + 1 < conv.messages.length && conv.messages[index + 1].role === 'assistant') {
        conv.messages.splice(index, 2);
      } else {
        conv.messages.splice(index, 1);
      }
    } else {
      // If deleting assistant message directly
      conv.messages.splice(index, 1);
    }

    if (conv.messages.length === 0) {
      conv.title = 'New Chat';
      elements.currentChatTitle.textContent = 'New Chat';
    }

    saveConversations();
    renderConversationsList();
    renderMessages(false); // Pass false so screen stays in the exact same position!

    // Re-apply preserved scroll position
    if (container) {
      container.scrollTop = prevScrollTop;
    }
  }

  function renderMessages(shouldScrollToBottom = true) {
    const conv = getCurrentConversation();
    if (!conv || conv.messages.length === 0) {
      elements.welcomeHero.classList.remove('hidden');
      elements.messagesList.innerHTML = '';
      return;
    }

    elements.welcomeHero.classList.add('hidden');
    elements.messagesList.innerHTML = '';

    conv.messages.forEach((msg, index) => {
      appendMessageToDOM(msg, index);
    });

    if (shouldScrollToBottom) {
      scrollToBottom();
    }
  }

  function appendMessageToDOM(msg, index) {
    const row = document.createElement('div');
    row.className = `message-row ${msg.role}`;

    function sanitizeRenderedHtml(rawHtml) {
      if (!rawHtml) return '';
      const parser = new DOMParser();
      const doc = parser.parseFromString(rawHtml, 'text/html');
      // Remove executable / active elements
      doc.querySelectorAll('script, iframe, object, embed, form, meta, link, base, style').forEach(el => el.remove());
      // Remove inline event handlers and unsafe URL schemes
      doc.querySelectorAll('*').forEach(el => {
        Array.from(el.attributes).forEach(attr => {
          const name = attr.name.toLowerCase();
          const val = (attr.value || '').trim().toLowerCase();
          if (name.startsWith('on')) {
            el.removeAttribute(attr.name);
          } else if ((name === 'href' || name === 'src' || name === 'action') && (val.startsWith('javascript:') || val.startsWith('data:text/html') || val.startsWith('vbscript:'))) {
            el.removeAttribute(attr.name);
          }
        });
      });
      return doc.body.innerHTML;
    }

    const isUser = msg.role === 'user';
    let formattedContent = msg.content;
    if (!isUser && window.marked) {
      formattedContent = sanitizeRenderedHtml(marked.parse(msg.content));
    } else {
      formattedContent = `<p>${escapeHtml(msg.content)}</p>`;
    }

    function resolveSourceUrl(s) {
      if (s.url && typeof s.url === 'string' && s.url.trim()) {
        const trimmed = s.url.trim();
        if (trimmed.startsWith('http://') || trimmed.startsWith('https://') || trimmed.startsWith('/documents/file/')) {
          return trimmed;
        }
      }
      const doc = (s.document || '').trim();
      if (doc.startsWith('http://') || doc.startsWith('https://')) {
        return doc;
      }
      if (doc.endsWith('.pdf') || doc.endsWith('.txt') || doc.endsWith('.md')) {
        return `/documents/file/${encodeURIComponent(doc)}`;
      }
      // Match stock tickers like (AAPL), (MSFT), (GOOGL)
      const tickerMatch = doc.match(/\(([A-Z0-9\.\^]+)\)/i);
      if (tickerMatch && tickerMatch[1]) {
        return `https://finance.yahoo.com/quote/${encodeURIComponent(tickerMatch[1].toUpperCase())}`;
      }
      return '';
    }

    let sourcesHtml = '';
    if (msg.sources && msg.sources.length > 0) {
      // Deduplicate sources by URL and title
      const uniqueSources = [];
      const seenSourceKeys = new Set();
      for (const s of msg.sources) {
        const u = resolveSourceUrl(s);
        const key = (u || s.document || '').toLowerCase();
        if (!seenSourceKeys.has(key)) {
          seenSourceKeys.add(key);
          uniqueSources.push({ ...s, resolvedUrl: u });
        }
      }

      const verifiedSources = uniqueSources.filter(s => s.resolvedUrl && s.resolvedUrl.trim().length > 0);

      if (verifiedSources.length > 0) {
        sourcesHtml = `
          <div class="sources-container">
            <div class="sources-header">Original Sources & Verification (Click to verify)</div>
            <div class="citation-chips">
              ${verifiedSources.map(s => {
                const url = s.resolvedUrl;
                const label = escapeHtml(s.document) + (s.page ? ' (p. ' + s.page + ')' : '');
                return `
                  <a href="${url}" target="_blank" rel="noopener noreferrer" class="citation-card clickable-source" title="Open original source: ${url}">
                    <i data-lucide="link" style="width: 11px; height: 11px;"></i>
                    <span>${label}</span>
                    <i data-lucide="external-link" class="ext-link-icon" style="width: 10px; height: 10px; margin-left: 2px;"></i>
                  </a>
                `;
              }).join('')}
            </div>
          </div>
        `;
      }
    }

    const actionButtons = isUser ? `
      <div class="message-footer-actions user-actions">
        <button class="msg-action-btn copy-msg-btn" title="Copy question">
          <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>
          Copy
        </button>
        <button class="msg-action-btn delete-msg-btn" title="Delete question">
          <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>
          Delete
        </button>
      </div>
    ` : `
      <div class="message-footer-actions assistant-actions">
        <button class="msg-action-btn copy-msg-btn" title="Copy response">
          <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>
          Copy
        </button>
        <button class="msg-action-btn delete-msg-btn" title="Delete message">
          <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>
          Delete
        </button>
        ${msg.latency ? `<span>${msg.latency}s</span>` : ''}
      </div>
    `;

    function renderSecurityNoticeHtml(notice) {
      if (!notice || !notice.security_notice) return '';
      const status = (notice.status || 'BLOCKED').toUpperCase();
      const statusSlug = status.toLowerCase().replace(/_/g, '-');
      const title = escapeHtml(notice.title || 'Security Notice');
      const message = escapeHtml(notice.message || '');
      const footer = notice.notice_footer ? `<div class="security-notice-footer">${escapeHtml(notice.notice_footer)}</div>` : '';

      let iconSvg = '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
      if (status === 'MASKED' || status === 'REDACTED') {
        iconSvg = '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>';
      } else if (status === 'WARNED' || status === 'REQUIRE_CONFIRMATION' || status === 'RATE_LIMITED') {
        iconSvg = '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>';
      } else if (status === 'ACCESS_DENIED' || status === 'AUTHENTICATION_REQUIRED') {
        iconSvg = '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>';
      }

      const retryHtml = (status === 'RATE_LIMITED' && notice.retry_after)
        ? `<div class="security-retry-countdown" data-retry="${Number(notice.retry_after)}">Retry available in <strong>${Number(notice.retry_after)}s</strong></div>`
        : '';

      return `
        <div class="security-notice-card status-${statusSlug}" role="alert">
          <div class="security-notice-header">
            <span class="security-notice-icon">${iconSvg}</span>
            <span class="security-notice-title">${title}</span>
          </div>
          <div class="security-notice-body">${message}</div>
          ${retryHtml}
          ${footer}
        </div>
      `;
    }

    const securityNoticeHtml = (!isUser && msg.securityNotice) ? renderSecurityNoticeHtml(msg.securityNotice) : '';
    const isBlockedOnly = !isUser && msg.securityNotice && msg.requestProcessed === false;

    row.innerHTML = `
      <div class="message-body">
        ${isBlockedOnly ? securityNoticeHtml : `
          ${securityNoticeHtml}
          <div class="message-bubble">
            ${formattedContent}
            ${sourcesHtml}
          </div>
        `}
        ${actionButtons}
      </div>
    `;

    // Start countdown timer for RATE_LIMITED notifications
    const countdownEl = row.querySelector('.security-retry-countdown');
    if (countdownEl) {
      let remaining = parseInt(countdownEl.getAttribute('data-retry') || '0', 10);
      if (remaining > 0) {
        const timer = setInterval(() => {
          remaining -= 1;
          if (remaining <= 0) {
            clearInterval(timer);
            countdownEl.innerHTML = 'You may send a new message now.';
          } else {
            countdownEl.innerHTML = `Retry available in <strong>${remaining}s</strong>`;
          }
        }, 1000);
      }
    }

    const copyBtn = row.querySelector('.copy-msg-btn');
    if (copyBtn) {
      copyBtn.addEventListener('click', () => {
        navigator.clipboard.writeText(msg.content);
        const origContent = copyBtn.innerHTML;
        copyBtn.innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg> Copied';
        setTimeout(() => {
          copyBtn.innerHTML = origContent;
        }, 1500);
      });
    }

    const delBtn = row.querySelector('.delete-msg-btn');
    if (delBtn) {
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (state.isGenerating) return;
        deleteMessage(index);
      });
    }

    elements.messagesList.appendChild(row);
    if (window.lucide) window.lucide.createIcons();
  }

  function scrollToBottom() {
    elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
  }

  // --- SEND MESSAGE WITH LIVE TOKEN STREAMING ---
  async function sendMessage() {
    const text = elements.chatInput.value.trim();
    if (!text || state.isGenerating) return;

    const conv = getCurrentConversation();
    if (!conv) return;

    if (conv.messages.length === 0) {
      const safeTitleText = text.replace(/\b(?:sk-or-v1-[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|(?:postgres(?:ql)?|mysql|mongodb|redis):\/\/[^\s]+)\b/gi, '[REDACTED]');
      conv.title = safeTitleText.length > 28 ? safeTitleText.slice(0, 28) + '...' : safeTitleText;
      elements.currentChatTitle.textContent = conv.title;
      saveConversations();
    }

    const userMessage = {
      role: 'user',
      content: text,
      timestamp: new Date().toISOString()
    };

    conv.messages.push(userMessage);
    elements.chatInput.value = '';
    elements.chatInput.style.height = 'auto';
    elements.sendBtn.disabled = true;
    state.isGenerating = true;

    renderMessages();
    elements.agentThinkingCard.classList.remove('hidden');
    scrollToBottom();

    const startTime = performance.now();

    // Prepare placeholder assistant message in state for live streaming tokens
    const assistantMessage = {
      role: 'assistant',
      content: '',
      agent: 'general_agent',
      sources: [],
      latency: null,
      timestamp: new Date().toISOString()
    };
    conv.messages.push(assistantMessage);

    try {
      // Provide prior conversation history turns so backend memory is never lost across app restarts
      const priorTurns = conv.messages
        .slice(0, -2) // exclude current userMessage and assistant placeholder
        .slice(-10)   // sliding window of recent turns
        .map(m => ({ role: m.role, content: m.content }));

      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conversation_id: conv.id,
          message: text,
          stream: true,
          history: priorTurns
        })
      });

      if (!res.ok) {
        let errData = null;
        try {
          errData = await res.json();
        } catch (_) {}

        if (errData && errData.status && errData.message) {
          const retryHeader = res.headers.get('Retry-After');
          if (!errData.retry_after && retryHeader) {
            errData.retry_after = parseInt(retryHeader, 10) || null;
          }
          assistantMessage.securityNotice = errData;
          assistantMessage.requestProcessed = false;
          assistantMessage.content = '';

          // Never store unmasked credentials or secrets in local conversation history or sidebar title
          if (errData.message.toLowerCase().includes('credential') || errData.message.toLowerCase().includes('api key')) {
            userMessage.content = '[Message redacted for security — sensitive credential detected]';
            if (conv.messages.length <= 2) {
              conv.title = 'Security Notice';
              elements.currentChatTitle.textContent = conv.title;
            }
          }
          return;
        }
        throw new Error('Something went wrong while processing your request. Please try again later.');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop(); // Keep unfinished line in buffer

        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith('data: ')) {
            const jsonStr = trimmed.slice(6);
            try {
              const event = JSON.parse(jsonStr);
              if (event.type === 'status') {
                if (elements.agentThinkingCard) {
                  const label = elements.agentThinkingCard.querySelector('.agent-name-tag');
                  if (label) label.textContent = event.content;
                }
              } else if (event.type === 'metadata') {
                assistantMessage.agent = event.agent || 'general_agent';
                assistantMessage.sources = event.sources || [];
                assistantMessage.latency = event.latency;
                if (event.security_notice) {
                  assistantMessage.securityNotice = {
                    status: event.status,
                    title: event.security_title,
                    message: event.security_message,
                    notice_footer: event.security_footer,
                    security_notice: true,
                    request_processed: event.request_processed !== false
                  };
                }
                elements.agentThinkingCard.classList.add('hidden');
              } else if (event.type === 'token') {
                elements.agentThinkingCard.classList.add('hidden');
                assistantMessage.content += event.content;
                renderMessages();
                scrollToBottom();
              } else if (event.type === 'security_interrupted' || event.type === 'security_blocked') {
                elements.agentThinkingCard.classList.add('hidden');
                assistantMessage.securityNotice = event;
                assistantMessage.requestProcessed = false;
                if (event.type === 'security_blocked') {
                  assistantMessage.content = '';
                }
                renderMessages();
                scrollToBottom();
              } else if (event.type === 'error') {
                assistantMessage.securityNotice = {
                  status: 'INTERNAL_ERROR',
                  title: 'Service Notice',
                  message: 'Something went wrong while processing your request. Please try again later.',
                  security_notice: true,
                  request_processed: false
                };
                assistantMessage.requestProcessed = false;
                assistantMessage.content = '';
                renderMessages();
              }
            } catch (e) {
              // ignore parse errors on partial chunks
            }
          }
        }
      }

      if (!assistantMessage.latency) {
        assistantMessage.latency = ((performance.now() - startTime) / 1000).toFixed(2);
      }
    } catch (err) {
      assistantMessage.securityNotice = {
        status: 'INTERNAL_ERROR',
        title: 'Service Notice',
        message: 'Something went wrong while processing your request. Please try again later.',
        security_notice: true,
        request_processed: false
      };
      assistantMessage.requestProcessed = false;
      assistantMessage.content = '';
    } finally {
      elements.agentThinkingCard.classList.add('hidden');
      state.isGenerating = false;
      elements.sendBtn.disabled = elements.chatInput.value.trim().length === 0;
      saveConversations();
      renderMessages();
      scrollToBottom();
    }
  }

  function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, '&amp;')
              .replace(/</g, '&lt;')
              .replace(/>/g, '&gt;')
              .replace(/"/g, '&quot;')
              .replace(/'/g, '&#039;');
  }
});
