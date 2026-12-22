/** Resize handlers that change the size of an ancestor must run outside
 * ResizeObserver delivery. Coalesce these changes into the next frame. */
export function observeLayout(elements: Element[], measure: () => void): () => void {
	let frame: number | undefined;
	const observer = new ResizeObserver(() => {
		frame ??= requestAnimationFrame(() => {
			frame = undefined;
			measure();
		});
	});

	for (const element of elements) observer.observe(element);

	return () => {
		observer.disconnect();
		if (frame !== undefined) cancelAnimationFrame(frame);
	};
}
