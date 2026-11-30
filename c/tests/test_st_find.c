/* Focused, hermetic contract tests for st_find()/st_has()/st_numel()/st_nbytes().
 *
 * These are pure name-lookup/selection helpers in st.h with no prior direct
 * coverage (test_st.c only exercises bf16/f16 conversion and st_hash).  The
 * production helpers do no I/O: the linear path is a strcmp scan, the indexed
 * path is open-addressing probe using st_hash; the wrappers just read fields
 * off the returned st_tensor.
 *
 * st.h references mmap()/PROT_READ/etc. but does not include <sys/mman.h> on
 * Linux.  We pre-include it here so this harness compiles on its own without
 * modifying production code.  No shard files, network, GPU or services used. */
#define _GNU_SOURCE
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>

#include "../st.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static st_tensor g_t[5];
static char *g_names[5] = {"alpha", "beta", "gamma", "dup", "dup"};

static void seed(shards *S) {
    memset(S, 0, sizeof *S);
    S->t = g_t;
    S->n = 5;
    for (int i = 0; i < 5; i++) {
        g_t[i].name = g_names[i];
        g_t[i].numel = 100 + i;
        g_t[i].nbytes = 1000 + i;
    }
}

/* Mirror st.h's own index build (lines 182-189) verbatim. */
static void build_index(shards *S) {
    S->hcap = 1;
    while (S->hcap < S->n * 2) S->hcap <<= 1;
    S->hidx = malloc((size_t)S->hcap * sizeof(int));
    for (int i = 0; i < S->hcap; i++) S->hidx[i] = -1;
    for (int i = 0; i < S->n; i++) {
        uint64_t h = st_hash(S->t[i].name) & (S->hcap - 1);
        while (S->hidx[h] >= 0) h = (h + 1) & (S->hcap - 1);
        S->hidx[h] = i;
    }
}

static int linear_path(void) {
    shards S;
    seed(&S);                       /* S.hidx == NULL -> linear fallback */
    CHECK(st_find(&S, "alpha") == &g_t[0]);
    CHECK(st_find(&S, "gamma") == &g_t[2]);
    CHECK(st_find(&S, "dup") == &g_t[3]);   /* first duplicate wins */
    CHECK(st_find(&S, "absent") == NULL);
    CHECK(st_find(&S, "") == NULL);
    CHECK(st_has(&S, "alpha") == 1);
    CHECK(st_has(&S, "absent") == 0);
    CHECK(st_numel(&S, "beta") == 101);
    CHECK(st_nbytes(&S, "beta") == 1001);
    CHECK(st_numel(&S, "absent") == -1);
    CHECK(st_nbytes(&S, "absent") == -1);

    shards E;                        /* empty table */
    memset(&E, 0, sizeof E);
    E.t = g_t; E.n = 0;
    CHECK(st_find(&E, "alpha") == NULL);
    CHECK(st_has(&E, "alpha") == 0);
    return 0;
}

static int hash_path(void) {
    shards S;
    seed(&S);
    build_index(&S);                 /* S.hidx != NULL -> probe path */
    CHECK(st_find(&S, "alpha") == &g_t[0]);
    CHECK(st_find(&S, "beta") == &g_t[1]);
    CHECK(st_find(&S, "gamma") == &g_t[2]);
    /* "dup" is inserted at indices 3 and 4 (a forced bucket collision); the
     * probe must return the first insert, never the later duplicate. */
    CHECK(st_find(&S, "dup") == &g_t[3]);
    CHECK(st_find(&S, "absent") == NULL);
    CHECK(st_find(&S, "") == NULL);
    CHECK(st_numel(&S, "beta") == 101);
    CHECK(st_nbytes(&S, "gamma") == 1002);
    CHECK(st_has(&S, "dup") == 1);
    CHECK(st_has(&S, "absent") == 0);
    free(S.hidx);
    return 0;
}

int main(void) {
    if (linear_path()) return 1;
    if (hash_path()) return 1;
    puts("st_find lookup contract tests: ok");
    return 0;
}
