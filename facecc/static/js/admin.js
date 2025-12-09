let systemEnabled = true;

async function loadSystemStatus() {
    try {
        const resp = await fetch('/admin/system-status');
        const data = await resp.json();
        systemEnabled = data.recognition_enabled;
        document.getElementById('status-text').textContent = systemEnabled ? 'Activo' : 'Desactivado';
        document.getElementById('status-text').style.color = systemEnabled ? '#4CAF50' : '#f44336';
    } catch (e) {
        console.error('Error loading status:', e);
    }
}

document.getElementById('toggle-btn').addEventListener('click', async () => {
    try {
        const resp = await fetch('/admin/system-toggle', { method: 'POST' });
        const data = await resp.json();
        systemEnabled = data.recognition_enabled;
        document.getElementById('status-text').textContent = systemEnabled ? 'Activo' : 'Desactivado';
        document.getElementById('status-text').style.color = systemEnabled ? '#4CAF50' : '#f44336';
    } catch (e) {
        alert('Error toggling system');
    }
});

async function loadFaces() {
    try {
        const resp = await fetch('/admin/faces');
        const faces = await resp.json();
        const list = document.getElementById('faces-list');
        const count = document.getElementById('face-count');
        
        count.textContent = faces.length;
        list.innerHTML = '';
        
        faces.forEach(face => {
            const div = document.createElement('div');
            div.className = 'face-card';
            div.innerHTML = `
                <span class="face-name">${face.name}</span>
                <button class="delete-btn" data-id="${face.id}">Eliminar</button>
            `;
            list.appendChild(div);
        });
        
        document.querySelectorAll('.delete-btn').forEach(btn => {
            btn.addEventListener('click', async (e) => {
                const id = e.target.dataset.id;
                if (confirm('¿Eliminar esta cara?')) {
                    await fetch(`/admin/faces/${id}`, { method: 'DELETE' });
                    loadFaces();
                }
            });
        });
    } catch (e) {
        console.error('Error loading faces:', e);
    }
}

// File count display
document.getElementById('face-images').addEventListener('change', (e) => {
    const count = e.target.files.length;
    document.getElementById('file-count').textContent = `${count} archivo(s) seleccionado(s)`;
    document.getElementById('file-count').style.color = (count >= 3 && count <= 20) ? 'green' : 'red';
});

document.getElementById('add-face-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const name = document.getElementById('face-name').value.trim();
    const files = document.getElementById('face-images').files;
    const status = document.getElementById('upload-status');
    
    if (!name || files.length === 0) {
        status.textContent = 'Completa todos los campos';
        status.style.color = 'red';
        return;
    }
    
    if (files.length < 3) {
        status.textContent = 'Mínimo 3 fotos requeridas';
        status.style.color = 'red';
        return;
    }
    
    if (files.length > 20) {
        status.textContent = 'Máximo 20 fotos permitidas';
        status.style.color = 'red';
        return;
    }
    
    const formData = new FormData();
    formData.append('name', name);
    for (let i = 0; i < files.length; i++) {
        formData.append('files[]', files[i]);
    }
    
    status.textContent = `Procesando ${files.length} fotos...`;
    status.style.color = 'blue';
    
    try {
        const resp = await fetch('/admin/faces/bulk', { method: 'POST', body: formData });
        const data = await resp.json();
        
        if (resp.ok) {
            status.textContent = data.message;
            status.style.color = 'green';
            document.getElementById('add-face-form').reset();
            document.getElementById('file-count').textContent = '0 archivos seleccionados';
            loadFaces();
        } else {
            status.textContent = `Error: ${data.error}`;
            status.style.color = 'red';
        }
    } catch (e) {
        status.textContent = 'Error de red';
        status.style.color = 'red';
    }
});

// Retrain classifier
document.getElementById('retrain-btn').addEventListener('click', async () => {
    const btn = document.getElementById('retrain-btn');
    const status = document.getElementById('retrain-status');
    
    btn.disabled = true;
    btn.textContent = 'Reentrenando...';
    status.textContent = 'Esto puede tomar hasta 2 minutos...';
    status.style.color = 'blue';
    
    try {
        const resp = await fetch('/admin/retrain', { method: 'POST' });
        const data = await resp.json();
        
        if (resp.ok) {
            status.textContent = `✓ ${data.message}`;
            status.style.color = 'green';
        } else {
            status.textContent = `Error: ${data.error}`;
            status.style.color = 'red';
        }
    } catch (e) {
        status.textContent = 'Error de red o timeout';
        status.style.color = 'red';
    } finally {
        btn.disabled = false;
        btn.textContent = 'Reentrenar Ahora';
    }
});

async function loadLogs() {
    try {
        const resp = await fetch('/admin/logs?lines=50');
        const logs = await resp.json();
        document.getElementById('logs-display').textContent = logs.join('\n') || 'Sin registros';
    } catch (e) {
        console.error('Error loading logs:', e);
    }
}

document.getElementById('refresh-logs').addEventListener('click', loadLogs);

// Threshold management
async function loadThreshold() {
    try {
        const resp = await fetch('/admin/threshold');
        const data = await resp.json();
        document.getElementById('threshold-input').value = data.threshold;
    } catch (e) {
        console.error('Error loading threshold:', e);
    }
}

document.getElementById('update-threshold').addEventListener('click', async () => {
    const threshold = parseFloat(document.getElementById('threshold-input').value);
    const statusSpan = document.getElementById('threshold-status');
    
    if (isNaN(threshold) || threshold < 0 || threshold > 1) {
        statusSpan.textContent = '⚠️ Valor debe estar entre 0 y 1';
        statusSpan.style.color = '#f44336';
        return;
    }
    
    try {
        const resp = await fetch('/admin/threshold', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ threshold })
        });
        
        const data = await resp.json();
        if (data.success) {
            statusSpan.textContent = `✓ Actualizado a ${threshold}`;
            statusSpan.style.color = '#4CAF50';
            setTimeout(() => { statusSpan.textContent = ''; }, 3000);
        } else {
            statusSpan.textContent = '✗ Error: ' + data.error;
            statusSpan.style.color = '#f44336';
        }
    } catch (e) {
        statusSpan.textContent = '✗ Error de conexión';
        statusSpan.style.color = '#f44336';
    }
});

// Init
loadSystemStatus();
loadFaces();
loadLogs();
loadThreshold();
setInterval(loadLogs, 10000); // auto-refresh logs every 10s