import { useEffect, useRef, useState } from "react";
import { copyText } from "../hooks";

type CopyButtonProps = {
  text: string;
  label?: string;
  copiedLabel?: string;
  className?: string;
  title?: string;
};

export function CopyButton({
  text,
  label = "Copy",
  copiedLabel = "Copied",
  className = "button button-quiet",
  title,
}: CopyButtonProps) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
      }
    },
    [],
  );

  const copy = async () => {
    if (await copyText(text)) {
      setCopied(true);
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
      }
      timer.current = window.setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <button
      type="button"
      className={className}
      onClick={() => void copy()}
      title={title ?? `Copy ${label.toLowerCase()}`}
      aria-live="polite"
    >
      {copied ? copiedLabel : label}
    </button>
  );
}
