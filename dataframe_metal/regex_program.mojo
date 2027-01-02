"""Lower a bounded regex_mojo program into a scalar transition table."""
from dataframe import StringColumn
from regex_mojo.syntax import Ast, NODE_REPEAT, parse
from regex_mojo.program import (
    Program,
    compile_program,
    consumes,
    OP_MATCH,
    OP_FAIL,
    OP_SPLIT,
    OP_LOOK,
    OP_NOP,
    OP_SAVE,
)
from regex_mojo.pikevm import look_holds
from .accelerator.gpu.regex_program import (
    PROGRAM_LIMIT,
    CHOICE_LIMIT,
    LONG_REPEAT,
    REPEAT_BYTES,
    VARIABLE_ARMS,
    PREFIX_ARMS,
    ACCEPT,
    CONSUME,
    BRANCH,
    ASSERT_AT,
    PASS,
    REJECT,
)


def _small_expansion(tree: Ast) -> Bool:
    # Limit nested repetition expansion before invoking the compiler.
    # Count expanded copies of consuming atoms, then enforce the
    # exact instruction cap on the resulting program.
    var sizes = List[Int]()
    for node in range(len(tree.kind)):
        var children = tree.count[node]
        var size = 0 if children else 1
        for i in range(children):
            var child = tree.kid(node, i)
            if child >= len(sizes):
                return False
            size += sizes[child]
        if tree.kind[node] == NODE_REPEAT:
            var copies = max(tree.a[node], tree.b[node])
            if tree.b[node] < 0 and copies > 1:
                copies += 1
            if copies > PROGRAM_LIMIT:
                return False
            size *= max(copies, 1)
        if size > PROGRAM_LIMIT:
            return False
        sizes.append(size)
    return True


def _look_mask(program: Program, look: UInt32) raises -> UInt32:
    # Query the same zero-width tests as the CPU for each possible
    # pair of neighbors. Empty on either side represents the row edge.
    var contexts: List[String] = ["!", "\n", "é", "_", ""]
    var examples = List[String]()
    for left in contexts:
        for right in contexts:
            examples.append(left + right)
    var neighbors = StringColumn(examples^)
    var mask = UInt32(0)
    for slot in range(25):
        if look_holds(
            program,
            look,
            neighbors._row_bytes(slot),
            contexts[slot // 5].byte_length(),
        ):
            mask |= UInt32(1) << UInt32(slot)
    return mask


def _append_word(mut out_bytes: List[UInt8], word: UInt32):
    for i in range(4):
        out_bytes.append(UInt8(word >> UInt32(8 * i)))


def _schedule(
    program: Program, mut order: List[Int], mut slots: List[Int]
) -> Bool:
    # A consuming instruction only needs the next character's table.
    # All other edges must reach an earlier instruction at this boundary.
    # A cycle of zero-width instructions requires the full CPU engine.
    while len(order) < len(program):
        var previous = len(order)
        for pc in range(len(program)):
            if slots[pc] >= 0:
                continue
            var op = program.op[pc]
            if not consumes(op) and op != OP_MATCH and op != OP_FAIL:
                if slots[Int(program.out[pc])] < 0:
                    continue
                if op == OP_SPLIT and slots[Int(program.arg[pc])] < 0:
                    continue
            slots[pc] = len(order)
            order.append(pc)
        if len(order) == previous:
            return False
    return True


def _encode_program(program: Program) raises -> List[UInt8]:
    var n = len(program)
    var intervals = len(program.boundaries)
    if n > PROGRAM_LIMIT or intervals > 8192 or not intervals:
        return List[UInt8]()
    var order = List[Int]()
    var slots = List[Int](length=n, fill=-1)
    if not _schedule(program, order, slots):
        return List[UInt8]()
    var encoded: List[UInt8] = [
        UInt8(n),
        UInt8(slots[program.start]),
        UInt8(intervals),
        UInt8(intervals >> 8),
    ]
    for pc in order:
        var op = program.op[pc]
        var target = 0
        var extra = UInt32(0)
        var code = REJECT
        if op == OP_MATCH:
            code = ACCEPT
        elif op != OP_FAIL:
            target = slots[Int(program.out[pc])]
            if consumes(op):
                code = CONSUME
            elif op == OP_SPLIT:
                code = BRANCH
                extra = UInt32(slots[Int(program.arg[pc])])
            elif op == OP_LOOK:
                code = ASSERT_AT
                extra = _look_mask(program, UInt32(program.arg[pc]))
            elif op == OP_SAVE or op == OP_NOP:
                # Reserve zero for a no-op. Opening and closing saves
                # carry their one-based slot into the capture kernel.
                code = PASS
                if op == OP_SAVE:
                    extra = UInt32(program.arg[pc]) + 1
            else:
                return List[UInt8]()
        encoded.append(UInt8(code))
        encoded.append(UInt8(target))
        _append_word(encoded, extra)
    # Build the mask once per alphabet class. All code points between
    # consecutive cuts have identical consuming and assertion behavior.
    var masks = List[UInt64]()
    for cp in program.class_rep:
        var mask = UInt64(0)
        for i in range(n):
            var pc = order[i]
            if consumes(program.op[pc]) and program.step(pc, cp):
                mask |= UInt64(1) << UInt64(i)
        masks.append(mask)
    for i in range(intervals):
        var cp = program.boundaries[i]
        var index = Int(program.interval_class[i])
        var ascii_word = (
            65 <= cp <= 90 or 97 <= cp <= 122 or 48 <= cp <= 57 or cp == 95
        )
        var context = (
            1 if cp
            == 10 else 3 if ascii_word else 2 if program.class_word[
                index
            ] else 0
        )
        var mask = masks[index]
        _append_word(encoded, cp | (UInt32(context) << 24))
        _append_word(encoded, UInt32(mask))
        _append_word(encoded, UInt32(mask >> 32))
    return encoded^


def regex_program_bytes(pattern: String) -> List[UInt8]:
    var names = List[String]()
    return regex_program_bytes(pattern, names)


def regex_program_bytes(
    pattern: String, mut names: List[String]
) -> List[UInt8]:
    if pattern.byte_length() > 256:
        return List[UInt8]()
    try:
        var tree = parse(pattern)
        if _small_expansion(tree):
            var program = compile_program(tree, False)
            var result = _encode_program(program)
            if result:
                for i in range(1, len(tree.names)):
                    names.append(
                        tree.names[i].copy() if tree.names[i] else String(i)
                    )
            return result^
    except:
        pass
    return List[UInt8]()


def _finish_repeat(mut table: List[UInt8], copies: Int):
    table[3] = UInt8((copies - 1) & 255)
    if copies > 256:
        table[1] |= UInt8(LONG_REPEAT)
        table.append(UInt8((copies - 1) >> 8))


def fixed_regex_bytes(pattern: String, mut alternatives: Bool) -> List[UInt8]:
    """Lower exact literals or a repeated choice of bounded literals."""
    from regex_mojo.syntax import (
        NODE_LITERAL,
        NODE_CONCAT,
        NODE_GROUP,
        NODE_ALTERNATE,
    )
    from unicode_mojo.utf8 import unsafe_append_codepoint

    if pattern.byte_length() > 256:
        return List[UInt8]()
    try:
        var tree = parse(pattern)
        # Only ignore captures for whole-match predicates. An alternation
        # must be the complete body of an exact, positive repetition.
        var root = tree.root
        while tree.kind[root] == NODE_GROUP:
            root = tree.kid(root, 0)
        var choice = -1
        var copies = tree.a[root]
        if (
            tree.kind[root] == NODE_REPEAT
            and copies > 0
            and copies == tree.b[root]
        ):
            var body = tree.kid(root, 0)
            while tree.kind[body] == NODE_GROUP:
                body = tree.kid(body, 0)
            if tree.kind[body] == NODE_ALTERNATE:
                choice = body
        # Children precede parents. Bound every intermediate, including
        # nested repeats, before duplicating its bytes.
        var parts = List[List[UInt8]]()
        for node in range(len(tree.kind)):
            var kind = tree.kind[node]
            var part = List[UInt8]()
            if node == choice:
                var branches = tree.count[node]
                if branches < 2 or branches > 16:
                    return List[UInt8]()
                var shortest = CHOICE_LIMIT
                var longest = 0
                var total = 0
                for i in range(branches):
                    var width = len(parts[tree.kid(node, i)])
                    if not width or copies > REPEAT_BYTES // width:
                        return List[UInt8]()
                    shortest = min(shortest, width)
                    longest = max(longest, width)
                    total += width
                var variable = shortest != longest
                var header = 6 + branches if variable else 4
                if header + total + Int(copies > 256) > CHOICE_LIMIT:
                    return List[UInt8]()
                # Preserve the four-byte fixed-width format. Variable
                # arms add a minimum width and relative byte boundaries.
                var table: List[UInt8] = [
                    0,
                    UInt8(branches),
                    UInt8(longest - 1),
                    0,
                ]
                if variable:
                    var mode = VARIABLE_ARMS | branches
                    table.append(UInt8(shortest - 1))
                    table.append(0)
                    var offset = 0
                    for i in range(branches):
                        ref arm = parts[tree.kid(node, i)]
                        offset += len(arm)
                        table.append(UInt8(offset))
                        for j in range(i):
                            ref previous = parts[tree.kid(node, j)]
                            if len(previous) == len(arm):
                                continue
                            var prefix = True
                            for jbyte in range(min(len(previous), len(arm))):
                                if previous[jbyte] != arm[jbyte]:
                                    prefix = False
                                    break
                            if prefix:
                                mode |= PREFIX_ARMS
                    if (
                        mode & PREFIX_ARMS
                        and (longest - shortest) * copies > CHOICE_LIMIT
                    ):
                        return List[UInt8]()
                    table[1] = UInt8(mode)
                for i in range(branches):
                    table.extend(parts[tree.kid(node, i)].copy())
                _finish_repeat(table, copies)
                alternatives = True
                return table^
            if kind == NODE_LITERAL:
                unsafe_append_codepoint(part, tree.a[node])
            elif kind == NODE_REPEAT:
                var count = tree.a[node]
                if count < 1 or count != tree.b[node]:
                    return List[UInt8]()
                ref child = parts[tree.kid(node, 0)]
                if not child or count > REPEAT_BYTES // len(child):
                    return List[UInt8]()
                if count > CHOICE_LIMIT // len(child):
                    # Only a whole repetition can use a one-arm table.
                    if (
                        node != root
                        or 4 + len(child) + Int(count > 256) > CHOICE_LIMIT
                    ):
                        return List[UInt8]()
                    var table: List[UInt8] = [0, 1, UInt8(len(child) - 1), 0]
                    table.extend(child.copy())
                    _finish_repeat(table, count)
                    alternatives = True
                    return table^
                for _ in range(count):
                    part.extend(child.copy())
            elif kind == NODE_GROUP or kind == NODE_CONCAT:
                for i in range(tree.count[node]):
                    ref segment = parts[tree.kid(node, i)]
                    if len(part) + len(segment) > 256:
                        return List[UInt8]()
                    part.extend(segment.copy())
            else:
                return List[UInt8]()
            parts.append(part^)
        return parts[tree.root].copy()
    except:
        return List[UInt8]()
