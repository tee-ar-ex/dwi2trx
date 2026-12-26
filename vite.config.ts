import { defineConfig } from 'vite'

// dwi2trx deploys to the GitHub Pages project subpath
// https://neurolabusc.github.io/dwi2trx/ — base must match so assets resolve.
// Switch base to '/' (and add public/CNAME) if a custom apex domain is set up.
export default defineConfig({
  base: '/dwi2trx/',
  server: {
    open: true,
    port: 8091,
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'esnext',
  },
  // Prebundling breaks the `new URL(..., import.meta.url)` workers and assets
  // these packages load at run time.
  optimizeDeps: {
    exclude: [
      '@brainchop/core',
      '@dipy/gpu-streamlines',
      '@niivue/dcm2niix',
      '@niivue/niimath',
    ],
  },
})
