<script lang="ts">
	import { modelsStore, serverStore } from '#lib/stores/index.ts';

	let { welcome = false }: { welcome?: boolean } = $props();
	const id = $derived(modelsStore.activeModelId);
	const model = $derived(id ? modelsStore.findModelByName(id) : null);
	const router = $derived(serverStore.isRouterMode);
	const caps = $derived(model?.capabilities ?? []);
	// Both local providers share the mlx API role. Their runtime labels are explicit.
	const dwarfStar = $derived(caps.includes('dwarfstar_runtime'));
	const mlx = $derived(!dwarfStar && (caps.includes('mlx_runtime') || String(serverStore.props?.role) === 'mlx'));
	const apple = $derived(!dwarfStar && !mlx && id === 'foundation');
	const backend = $derived(
		dwarfStar ? 'DwarfStar' :
		apple ? 'Apple Intelligence' :
		mlx ? 'Swift MLX' : model?.name.match(/\(([^)]+)\)$/)?.[1] ?? 'Router'
	);

	// Reuse the chat's props cache. A late reply for a different model cannot change
	// the active strip, and a standalone chat needs no additional request.
	const props = $derived.by(() => {
		if (!router) return serverStore.props;
		void modelsStore.props.cacheVersion;
		return id ? modelsStore.props.getModelProps(id) : null;
	});
	const context = $derived(props?.default_generation_settings?.n_ctx ?? model?.contextLength);
	const features = $derived([
		(props?.modalities?.vision || caps.includes('vision')) && 'Vision',
		(caps.includes('tools') || caps.includes('tool_calling')) && 'Tools',
		context && (context % 1024 === 0 ? context / 1024 + 'K' : context) + ' ctx'
	].filter(Boolean).join(' · '));
</script>

{#if welcome}
	<h1 class="afm-wordmark">AFM</h1>
	<div class="afm-sub">llama.cpp WebUI</div>
	{#if !router && model}
		<div class="afm-ai-badge" class:mlx class:apple>{backend}</div>
	{/if}
{:else if id}
	<div id="afm-model-info" data-model={id} data-backend={backend}>
		{backend}{features ? ' · ' + features : ''}
	</div>
{/if}

<style>
	/* The original Apple Intelligence glyph has white strokes on transparency. */
	.afm-ai-badge.apple::before {
		background-color: #8055cb;
		background-size: 80%;
		border-radius: 6px;
		width: 21px;
		height: 21px;
	}

	/* Leave the composer and its Send button usable beside the statistics drawer. */
	@media (min-width: 1100px) {
		:global(body:has(#afm-dash.open[data-mode="summary"]) .chat-screen) {
			padding-right: calc(398px + 1rem);
		}
	}
	@media (min-width: 1260px) {
		:global(body:has(#afm-dash.open[data-mode="details"]) .chat-screen) {
			padding-right: calc(560px + 1rem);
		}
	}
</style>
