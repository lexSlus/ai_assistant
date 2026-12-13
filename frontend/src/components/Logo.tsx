import React from 'react';

interface LogoProps {
  className?: string;
  size?: number;
  showText?: boolean;
}

const Logo: React.FC<LogoProps> = ({ className = "", size = 40, showText = true }) => {
  return (
    <div className={`flex items-center gap-3 ${className}`}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 100 100"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <linearGradient id="logo-gradient" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#7C3AED" />
            <stop offset="100%" stopColor="#6D28D9" />
          </linearGradient>
        </defs>
        <path
          d="M75 50C75 63.8071 63.8071 75 50 75C36.1929 75 25 63.8071 25 50C25 36.1929 36.1929 25 50 25C63.8071 25 75 36.1929 75 50Z"
          stroke="url(#logo-gradient)"
          strokeWidth="12"
          strokeLinecap="round"
        />
        <path
          d="M50 15C30.67 15 15 30.67 15 50C15 69.33 30.67 85 50 85C69.33 85 85 69.33 85 50L85 30"
          stroke="url(#logo-gradient)"
          strokeWidth="12"
          strokeLinecap="round"
        />
        <path
          d="M50 42L53 50L61 53L53 56L50 64L47 56L39 53L47 50L50 42Z"
          fill="url(#logo-gradient)"
        />
      </svg>
      {showText && (
        <div className="flex flex-col leading-tight">
          <span className="font-bold text-xl tracking-tight text-slate-900 dark:text-white uppercase">
            TAWFIQ
          </span>
          <span className="font-medium text-sm tracking-widest text-slate-500 dark:text-slate-400 uppercase">
            PLATFORM
          </span>
        </div>
      )}
    </div>
  );
};

export default Logo;
