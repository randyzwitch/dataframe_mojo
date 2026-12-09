/* The compiler gives @export and external_call different IR attributes.
 * Keep the C calls in their own translation unit. Mojo owns both ends of
 * the typed call, including ownership, raised errors and result storage. */
#include <stdint.h>

#define ENTRY(name) \
    extern intptr_t dataframe_export_##name(void); \
    intptr_t dataframe_native_##name(void) { return dataframe_export_##name(); }

#define KERNEL(name) \
    extern intptr_t dataframe_export_##name(intptr_t); \
    intptr_t dataframe_native_##name(intptr_t op) { return dataframe_export_##name(op); }

KERNEL(arithmetic)
ENTRY(cast_series)
KERNEL(comparisons)
ENTRY(plan_execute_node)
ENTRY(evaluate)
ENTRY(plan_stream_execute)
ENTRY(plan_execute_inputs)
ENTRY(plan_run_shared)
ENTRY(collect)
ENTRY(new_context)
ENTRY(profile)
KERNEL(unary)

#ifdef DATAFRAME_NATIVE_METAL
ENTRY(execute_composition)
ENTRY(execute_grouped)
ENTRY(execute_fractional_means)
ENTRY(execute_on_device)
ENTRY(execute_retained)
ENTRY(execute_timed)
#endif
