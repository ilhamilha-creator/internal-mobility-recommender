/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: { 950: '#0B1220', 900: '#121A2B', 800: '#1A2438', 700: '#24304A' },
        primary: { DEFAULT: '#5B6CFF', soft: '#8B96FF' },
        progress: '#22D3C5',
        opportunity: '#FFB547',
        success: '#34D399',
        danger: '#F87171',
        text: { primary: '#E6EAF2', secondary: '#94A3B8' },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      borderRadius: { xl2: '14px', xxl: '16px' },
    },
  },
  plugins: [],
}
