/** @type {import('tailwindcss').Config} */
// Limelight. `brand` reads CSS variables: dark lime for text on light surfaces, bright lime on dark surfaces.
const lime = (v) => `rgb(var(${v}) / <alpha-value>)`

export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Inter Variable"', 'Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        display: ['"Cormorant Garamond"', 'Georgia', '"Times New Roman"', 'serif'],
      },
      colors: {
        // graphite with a faint green undertone (dark mode surfaces)
        ink: { 950: '#0a0f0b', 900: '#0f1411', 850: '#161c17', 800: '#1c241d', 700: '#263026' },
        brand: {
          50: '#f7fee7', 100: '#ecfccb', 200: '#d9f99d',
          300: lime('--b300'), 400: lime('--b400'), 500: lime('--b500'), 600: lime('--b600'), 700: lime('--b700'),
        },
        // green-tinted neutrals replace the default cool greys everywhere
        slate: {
          50: '#f7f9f1', 100: '#eef2e2', 200: '#e3e8d3', 300: '#c5cdb2', 400: '#98a58a', 500: '#66705a',
          600: '#4b5442', 700: '#343b2c', 800: '#232a1c', 900: '#161c17', 950: '#0f1411',
        },
      },
      boxShadow: {
        glow: '0 0 0 1px rgba(132,204,22,.35), 0 10px 34px -12px rgba(132,204,22,.45)',
        soft: '0 1px 2px rgba(20,32,3,.05), 0 14px 34px -16px rgba(20,32,3,.22)',
      },
      keyframes: {
        shimmer: { '100%': { transform: 'translateX(100%)' } },
        drift: {
          '0%, 100%': { transform: 'translate3d(0,0,0) scale(1)' },
          '50%': { transform: 'translate3d(40px,-30px,0) scale(1.12)' },
        },
        drift2: {
          '0%, 100%': { transform: 'translate3d(0,0,0) scale(1.05)' },
          '50%': { transform: 'translate3d(-50px,35px,0) scale(.95)' },
        },
        sheen: { '0%': { transform: 'translateX(-130%) skewX(-20deg)' }, '100%': { transform: 'translateX(230%) skewX(-20deg)' } },
        dot: { '0%, 80%, 100%': { opacity: '.25', transform: 'scale(.8)' }, '40%': { opacity: '1', transform: 'scale(1.1)' } },
      },
      animation: {
        drift: 'drift 22s ease-in-out infinite',
        drift2: 'drift2 28s ease-in-out infinite',
        dot: 'dot 1.3s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
