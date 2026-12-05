type BrandMarkProps = {
  className?: string;
};

export function BrandMark({ className = "brand-mark" }: BrandMarkProps) {
  return <img className={className} src="/brand.svg" alt="" aria-hidden="true" />;
}
