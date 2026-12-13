import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Full app build — outputs index.html + assets (for deployment)
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    proxy: {
      '/api': {
        target: 'http://localhost:8002',
        changeOrigin: true,
      }
    },
    watch: {
      ignored: ['**/src-tauri/target/**'],
    },
  },
})
