<script lang="ts">
	let { class: className = '' }: { class?: string } = $props();
</script>

<img src="./favicon.svg" class={className} alt="AFM" />
