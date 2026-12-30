/**
 * The safety warning. It is the first thing on the page and, from tablet width up,
 * it stays at the top of the window while the page scrolls.
 */
export function WarningBanner() {
  return (
    <div
      role="region"
      aria-label="Safety warning"
      className="z-40 bg-alarm text-white shadow-md md:sticky md:top-0"
    >
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-6 py-4 md:flex-row md:items-center md:gap-7 md:py-5">
        <div className="flex items-center gap-3 lg:gap-4">
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden
            className="h-10 w-10 shrink-0 lg:h-14 lg:w-14"
          >
            <path d="M12 3.5 2.5 20h19L12 3.5Z" />
            <path d="M12 10v4.5" />
            <path d="M12 17.5h.01" />
          </svg>
          <p className="text-2xl font-black uppercase leading-none tracking-wide sm:whitespace-nowrap sm:text-3xl lg:text-4xl">
            Not for clinical use
          </p>
        </div>
        <p className="text-sm font-medium leading-snug md:border-l-2 md:border-white/50 md:pl-7 lg:text-base xl:text-lg xl:leading-snug">
          This is a research demo. It is not a medical device, it has not been clinically
          validated, and it can be wrong.{" "}
          <strong className="font-extrabold">
            Never use it to make a decision about a real patient. Never enter real patient
            information.
          </strong>
        </p>
      </div>
    </div>
  );
}
