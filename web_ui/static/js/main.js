/**
 * TaskCondDiff Web UI - Main JavaScript
 * Shared utilities and common functionality
 */

// ============================================================================
// Global State
// ============================================================================
const AppState = {
    isLoading: false,
    currentTask: null,
    notifications: []
};

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Format file size in human-readable format
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * Format duration in human-readable format
 */
function formatDuration(seconds) {
    if (seconds < 60) return `${Math.round(seconds)}s`;
    if (seconds < 3600) {
        const mins = Math.floor(seconds / 60);
        const secs = Math.round(seconds % 60);
        return `${mins}m ${secs}s`;
    }
    const hours = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    return `${hours}h ${mins}m`;
}

/**
 * Format timestamp to locale string
 */
function formatTimestamp(timestamp) {
    return new Date(timestamp).toLocaleString();
}

/**
 * Debounce function calls
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

/**
 * Throttle function calls
 */
function throttle(func, limit) {
    let inThrottle;
    return function executedFunction(...args) {
        if (!inThrottle) {
            func(...args);
            inThrottle = true;
            setTimeout(() => inThrottle = false, limit);
        }
    };
}

// ============================================================================
// API Helpers
// ============================================================================

/**
 * Make API request with error handling
 */
async function apiRequest(url, options = {}) {
    const defaultOptions = {
        headers: {
            'Content-Type': 'application/json'
        }
    };

    const mergedOptions = {
        ...defaultOptions,
        ...options,
        headers: {
            ...defaultOptions.headers,
            ...options.headers
        }
    };

    try {
        const response = await fetch(url, mergedOptions);
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || `HTTP ${response.status}`);
        }

        return { success: true, data };
    } catch (error) {
        console.error(`API Error [${url}]:`, error);
        return { success: false, error: error.message };
    }
}

/**
 * Upload file with progress tracking
 */
async function uploadFile(url, file, onProgress) {
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        const formData = new FormData();
        formData.append('file', file);

        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable && onProgress) {
                const percent = (e.loaded / e.total) * 100;
                onProgress(percent);
            }
        });

        xhr.addEventListener('load', () => {
            if (xhr.status >= 200 && xhr.status < 300) {
                try {
                    resolve(JSON.parse(xhr.responseText));
                } catch {
                    resolve({ success: true });
                }
            } else {
                reject(new Error(`Upload failed: ${xhr.status}`));
            }
        });

        xhr.addEventListener('error', () => reject(new Error('Upload failed')));
        xhr.addEventListener('abort', () => reject(new Error('Upload aborted')));

        xhr.open('POST', url);
        xhr.send(formData);
    });
}

// ============================================================================
// UI Components
// ============================================================================

/**
 * Show loading overlay
 */
function showLoading(text = 'Processing...') {
    const overlay = document.getElementById('loadingOverlay');
    const loadingText = document.getElementById('loadingText');

    if (overlay && loadingText) {
        loadingText.textContent = text;
        overlay.classList.remove('hidden');
    }
    AppState.isLoading = true;
}

/**
 * Hide loading overlay
 */
function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        overlay.classList.add('hidden');
    }
    AppState.isLoading = false;
}

/**
 * Show toast notification
 */
function showToast(message, type = 'info', duration = 5000) {
    const container = getOrCreateToastContainer();

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `
        <i class="fas ${getToastIcon(type)}"></i>
        <span>${message}</span>
        <button class="toast-close" onclick="this.parentElement.remove()">
            <i class="fas fa-times"></i>
        </button>
    `;

    container.appendChild(toast);

    // Animate in
    requestAnimationFrame(() => toast.classList.add('toast-visible'));

    // Auto remove
    if (duration > 0) {
        setTimeout(() => {
            toast.classList.remove('toast-visible');
            setTimeout(() => toast.remove(), 300);
        }, duration);
    }
}

function getOrCreateToastContainer() {
    let container = document.getElementById('toastContainer');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toastContainer';
        container.className = 'toast-container';
        document.body.appendChild(container);
    }
    return container;
}

function getToastIcon(type) {
    const icons = {
        success: 'fa-check-circle',
        error: 'fa-exclamation-circle',
        warning: 'fa-exclamation-triangle',
        info: 'fa-info-circle'
    };
    return icons[type] || icons.info;
}

/**
 * Show confirmation dialog
 */
function showConfirm(title, message) {
    return new Promise((resolve) => {
        const overlay = document.createElement('div');
        overlay.className = 'modal-overlay';
        overlay.innerHTML = `
            <div class="modal">
                <div class="modal-header">
                    <h3>${title}</h3>
                </div>
                <div class="modal-body">
                    <p>${message}</p>
                </div>
                <div class="modal-footer">
                    <button class="btn btn-secondary" data-action="cancel">Cancel</button>
                    <button class="btn btn-primary" data-action="confirm">Confirm</button>
                </div>
            </div>
        `;

        document.body.appendChild(overlay);
        requestAnimationFrame(() => overlay.classList.add('visible'));

        overlay.addEventListener('click', (e) => {
            const action = e.target.dataset.action;
            if (action) {
                overlay.classList.remove('visible');
                setTimeout(() => overlay.remove(), 300);
                resolve(action === 'confirm');
            }
        });
    });
}

// ============================================================================
// Form Validation
// ============================================================================

/**
 * Validate required fields in a form
 */
function validateForm(form) {
    const errors = [];
    const required = form.querySelectorAll('[required]');

    required.forEach(field => {
        if (!field.value.trim()) {
            errors.push({
                field: field.name || field.id,
                message: `${field.labels?.[0]?.textContent || 'Field'} is required`
            });
            field.classList.add('invalid');
        } else {
            field.classList.remove('invalid');
        }
    });

    return errors;
}

/**
 * Clear form validation errors
 */
function clearFormErrors(form) {
    form.querySelectorAll('.invalid').forEach(el => el.classList.remove('invalid'));
    form.querySelectorAll('.field-error').forEach(el => el.remove());
}

// ============================================================================
// Image Handling
// ============================================================================

/**
 * Load image and return dimensions
 */
function loadImage(src) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve({
            img,
            width: img.naturalWidth,
            height: img.naturalHeight
        });
        img.onerror = reject;
        img.src = src;
    });
}

/**
 * Create image preview from file
 */
function createImagePreview(file, maxSize = 512) {
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (e) => resolve(e.target.result);
        reader.readAsDataURL(file);
    });
}

// ============================================================================
// Chart Helpers
// ============================================================================

/**
 * Default chart options for consistent styling
 */
const defaultChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    interaction: {
        intersect: false,
        mode: 'index'
    },
    scales: {
        x: {
            grid: { color: 'rgba(255, 255, 255, 0.1)' },
            ticks: { color: '#8892b0' }
        },
        y: {
            grid: { color: 'rgba(255, 255, 255, 0.1)' },
            ticks: { color: '#8892b0' }
        }
    },
    plugins: {
        legend: {
            labels: { color: '#ccd6f6' }
        },
        tooltip: {
            backgroundColor: 'rgba(27, 38, 59, 0.95)',
            titleColor: '#ccd6f6',
            bodyColor: '#8892b0',
            borderColor: 'rgba(255, 255, 255, 0.1)',
            borderWidth: 1
        }
    }
};

/**
 * Chart color palette
 */
const chartColors = {
    primary: '#e0a458',
    secondary: '#64ffda',
    tertiary: '#82a0ff',
    quaternary: '#ff6b6b',
    backgrounds: [
        'rgba(224, 164, 88, 0.1)',
        'rgba(100, 255, 218, 0.1)',
        'rgba(130, 160, 255, 0.1)',
        'rgba(255, 107, 107, 0.1)'
    ]
};

// ============================================================================
// Keyboard Shortcuts
// ============================================================================

const shortcuts = {};

function applyTheme(theme) {
    const normalized = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', normalized);
    try {
        localStorage.setItem('taskcond_theme', normalized);
    } catch {}

    const toggle = document.getElementById('themeToggle');
    if (!toggle) return;
    const icon = toggle.querySelector('i');
    const label = toggle.querySelector('span');
    if (icon) {
        icon.className = normalized === 'light' ? 'fas fa-sun' : 'fas fa-moon';
    }
    if (label) {
        label.textContent = normalized === 'light' ? 'Light' : 'Dark';
    }
}

function initThemeToggle() {
    const toggle = document.getElementById('themeToggle');
    const current = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(current);
    if (!toggle) return;
    toggle.addEventListener('click', () => {
        const active = document.documentElement.getAttribute('data-theme') || 'dark';
        applyTheme(active === 'light' ? 'dark' : 'light');
    });
}

/**
 * Register keyboard shortcut
 */
function registerShortcut(key, callback, description) {
    shortcuts[key.toLowerCase()] = { callback, description };
}

/**
 * Handle keyboard events
 */
document.addEventListener('keydown', (e) => {
    // Ignore if typing in input
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;

    let key = '';
    if (e.ctrlKey) key += 'ctrl+';
    if (e.shiftKey) key += 'shift+';
    if (e.altKey) key += 'alt+';
    key += e.key.toLowerCase();

    const shortcut = shortcuts[key];
    if (shortcut) {
        e.preventDefault();
        shortcut.callback();
    }
});

// ============================================================================
// Local Storage Helpers
// ============================================================================

/**
 * Save to local storage with JSON serialization
 */
function saveToStorage(key, value) {
    try {
        localStorage.setItem(`taskcond_${key}`, JSON.stringify(value));
        return true;
    } catch {
        return false;
    }
}

/**
 * Load from local storage with JSON parsing
 */
function loadFromStorage(key, defaultValue = null) {
    try {
        const item = localStorage.getItem(`taskcond_${key}`);
        return item ? JSON.parse(item) : defaultValue;
    } catch {
        return defaultValue;
    }
}

// ============================================================================
// Health Check
// ============================================================================

/**
 * Check API health and update UI
 */
async function checkHealth() {
    const result = await apiRequest('/api/health');

    if (result.success) {
        const data = result.data;
        const statusEl = document.getElementById('systemStatus');

        if (statusEl) {
            const statusClass = data.gpu_available ? 'status-online' : 'status-warning';
            statusEl.className = `system-status ${statusClass}`;
            statusEl.innerHTML = `
                <i class="fas fa-circle"></i>
                <span>${data.gpu_available ? 'GPU Ready' : 'CPU Mode'}</span>
            `;
        }
    }
}

// ============================================================================
// Initialize
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
    initThemeToggle();

    // Health check every 30 seconds
    checkHealth();
    setInterval(checkHealth, 30000);

    // Hide nav on downward scroll, reveal on upward scroll.
    const nav = document.querySelector('.navbar');
    let prevY = window.scrollY;
    window.addEventListener('scroll', throttle(() => {
        if (!nav) return;
        const currentY = window.scrollY;
        const scrollingDown = currentY > prevY;
        if (scrollingDown && currentY > 80) {
            nav.classList.add('navbar-hidden');
        } else {
            nav.classList.remove('navbar-hidden');
        }
        prevY = currentY;
    }, 120));

    // Register common shortcuts
    registerShortcut('ctrl+/', () => {
        showToast('Shortcuts: Ctrl+/ for help, Esc to close modals', 'info');
    }, 'Show shortcuts help');

    registerShortcut('escape', () => {
        document.querySelectorAll('.modal-overlay.visible').forEach(m => {
            m.classList.remove('visible');
            setTimeout(() => m.remove(), 300);
        });
    }, 'Close modals');
});

// Export for use in other scripts
window.TaskCondUI = {
    formatFileSize,
    formatDuration,
    formatTimestamp,
    debounce,
    throttle,
    apiRequest,
    uploadFile,
    showLoading,
    hideLoading,
    showToast,
    showConfirm,
    validateForm,
    loadImage,
    defaultChartOptions,
    chartColors,
    saveToStorage,
    loadFromStorage
};
