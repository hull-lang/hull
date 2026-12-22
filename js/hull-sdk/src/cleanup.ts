// Failure-safe allocation and teardown for resources with an explicit `destroy()`.

/**
 * Runs a multi-step allocation. Pass each resource through `own`; if a later step
 * throws, every owned resource is destroyed and the original error is rethrown.
 */
export function allocateAll<T>(
  build: (own: <R extends { destroy(): void }>(resource: R) => R) => T,
): T {
  const owned: { destroy(): void }[] = [];
  try {
    return build((resource) => {
      owned.push(resource);
      return resource;
    });
  } catch (error) {
    for (const resource of owned) resource.destroy();
    throw error;
  }
}

/** Runs every step even when one throws, then rethrows the first error. */
export function runCleanups(steps: readonly (() => void)[]): void {
  const errors: unknown[] = [];
  for (const step of steps) {
    try {
      step();
    } catch (error) {
      errors.push(error);
    }
  }
  if (errors.length > 0) throw errors[0];
}
