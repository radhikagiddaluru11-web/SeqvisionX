import React from 'react';

export const AuroraBackground: React.FC = () => (
  <div className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-[#05070e]">
    <div className="absolute -top-40 -left-40 h-[520px] w-[520px] rounded-full bg-blue-600/20 blur-[140px]" />
    <div className="absolute top-1/4 -right-32 h-[480px] w-[480px] rounded-full bg-violet-600/18 blur-[150px]" />
    <div className="absolute -bottom-40 left-1/3 h-[500px] w-[500px] rounded-full bg-cyan-500/15 blur-[150px]" />
    <div
      className="absolute inset-0 opacity-[0.035]"
      style={{
        backgroundImage:
          'linear-gradient(to right, rgba(255,255,255,0.15) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.15) 1px, transparent 1px)',
        backgroundSize: '48px 48px',
      }}
    />
  </div>
);
