/* Standalone tests for the generated tokenizer Unicode classes.
 * Build from c/: cc -std=c11 -Wall -Wextra tests/test_tok_unicode.c -o test_tok_unicode
 */
#include <stdint.h>
#include <stdio.h>

#include "../tok_unicode.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

/* uni_in() is a binary search: the generated ranges must be non-empty,
 * ordered and non-overlapping for lookups at range boundaries to work. */
static int ranges_valid(const char *name, const uint32_t ranges[][2], int n, int declared_n)
{
    if (n != declared_n) {
        fprintf(stderr, "%s: %d ranges, header declares %d\n", name, n, declared_n);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        if (ranges[i][0] > ranges[i][1] || (i > 0 && ranges[i - 1][1] >= ranges[i][0])) {
            fprintf(stderr, "%s: bad range %d: [%04X,%04X]\n",
                    name, i, ranges[i][0], ranges[i][1]);
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    /* Happy path: ASCII letters, digits and whitespace are classified. */
    CHECK(is_L('A') && is_L('Z') && is_L('a') && is_L('z'));
    CHECK(is_N('0') && is_N('9'));
    CHECK(is_S('\t') && is_S('\n') && is_S('\r') && is_S(' '));

    /* Boundary/error cases: the code points just outside each range. */
    CHECK(!is_L('@') && !is_L('[') && !is_L('`') && !is_L('{'));
    CHECK(!is_N('/') && !is_N(':'));
    CHECK(!is_S('\b') && !is_S(0x0E) && !is_S('!') && !is_S('a'));
    CHECK(!is_L('1') && !is_N(' ') && !is_S('x'));

    /* Range edges, including a supplementary-plane letter and a non-letter. */
    CHECK(is_L(0x00AA) && !is_L(0x00A9) && !is_L(0x00AB));
    CHECK(is_N(0x0660) && !is_N(0x065F));
    CHECK(is_S(0x2000) && is_S(0x200A) && !is_S(0x200B) && is_S(0x3000));
    CHECK(is_L(0x10400) && !is_L(0x10FFFF));
    CHECK(!is_L(0x1F680) && !is_N(0x1F680) && !is_S(0x1F680));

    /* Binary-search preconditions for all three generated tables. */
    CHECK(ranges_valid("uni_L", uni_L, (int)(sizeof(uni_L) / sizeof(uni_L[0])), uni_L_n));
    CHECK(ranges_valid("uni_N", uni_N, (int)(sizeof(uni_N) / sizeof(uni_N[0])), uni_N_n));
    CHECK(ranges_valid("uni_S", uni_S, (int)(sizeof(uni_S) / sizeof(uni_S[0])), uni_S_n));

    puts("tokenizer unicode tests: ok");
    return 0;
}
