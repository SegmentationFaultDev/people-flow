import type { ReactElement } from 'react';

type IconName =
  | 'brand'
  | 'device'
  | 'enter'
  | 'exit'
  | 'people'
  | 'play'
  | 'upload'
  | 'video';
interface IconProps {
  name: IconName;
  className?: string;
}

export function Icon({ name, className }: IconProps): ReactElement {
  const shapes: Record<IconName, ReactElement> = {
    brand: (
      <>
        <circle cx="8" cy="7" r="2.5" />
        <path d="M3 19v-3a5 5 0 0 1 10 0v3M16 5l5 4-5 4M16 17h5" />
      </>
    ),
    device: (
      <>
        <rect x="3" y="4" width="18" height="13" rx="2" />
        <path d="M8 21h8M12 17v4" />
      </>
    ),
    enter: <path d="M12 4v15M6 13l6 6 6-6" />,
    exit: <path d="M12 20V5M6 11l6-6 6 6" />,
    people: (
      <>
        <circle cx="9" cy="7" r="3" />
        <path d="M3 20v-3a6 6 0 0 1 12 0v3M17 4a3 3 0 0 1 0 6M18 14a5 5 0 0 1 3 4v2" />
      </>
    ),
    play: <path d="M8 5l11 7-11 7V5Z" />,
    upload: <path d="M12 16V3M7 8l5-5 5 5M4 15v5h16v-5" />,
    video: (
      <>
        <rect x="3" y="4" width="18" height="16" rx="3" />
        <path d="M10 8l6 4-6 4V8Z" />
      </>
    ),
  };
  return (
    <svg
      className={className}
      aria-hidden="true"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
    >
      {shapes[name]}
    </svg>
  );
}
