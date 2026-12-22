const _Node = MOI.Nonlinear.Node
const _NODE_VARIABLE = MOI.Nonlinear.NODE_VARIABLE
const _NODE_MOI_VARIABLE = MOI.Nonlinear.NODE_MOI_VARIABLE
const _NODE_VALUE = MOI.Nonlinear.NODE_VALUE
const _NODE_CALL_MULTIVARIATE = MOI.Nonlinear.NODE_CALL_MULTIVARIATE
const _NODE_CALL_UNIVARIATE = MOI.Nonlinear.NODE_CALL_UNIVARIATE
const _NODE_COMPARISON = MOI.Nonlinear.NODE_COMPARISON
const _NODE_LOGIC = MOI.Nonlinear.NODE_LOGIC

"""
All rows of a model on one tape for reverse-mode derivatives. MOI's evaluator
keeps about 15 arrays for each row, which for millions of rows take many
gigabytes and much time to collect. The tape keeps one set of arrays, and does
the arithmetic of `MOI.Nonlinear.ReverseAD` in the same order, so values and
derivatives are the same to the last bit.

`nodes` holds the nodes of each row as MOI parses them: a parent comes before its
children, and each parent and value index counts from the start of the tape. The
nodes of row `i` are `starts[i]:starts[i + 1] - 1`. `children` holds the children
of each node in argument order, from `child_starts`, and `columns` the sorted
variables of each row, from `column_starts`. The other vectors hold the work of
one row.
"""
struct _TapeWork
    forward::Vector{Float64}
    partials::Vector{Float64}
    reverse::Vector{Float64}
    row_grad::Vector{Float64}
    arguments::Vector{Float64}
    argument_gradient::Vector{Float64}
end

function _TapeWork(longest::Int, widest::Int, max_row_cols::Int)
    _TapeWork(
        Vector{Float64}(undef, longest),
        Vector{Float64}(undef, longest),
        Vector{Float64}(undef, longest),
        Vector{Float64}(undef, max_row_cols),
        Vector{Float64}(undef, widest),
        Vector{Float64}(undef, widest),
    )
end

struct _RowTape
    operators::MOI.Nonlinear.OperatorRegistry
    nodes::Vector{_Node}
    values::Vector{Float64}
    starts::Vector{Int}
    child_starts::Vector{Int}
    children::Vector{Int}
    column_starts::Vector{Int}
    columns::Vector{Int}
    nonlinear::BitVector
    longest::Int
    widest::Int
    max_row_cols::Int
    work::_TapeWork
end

"""
Return the tape of `expression`, where MOI parsed row `i` from node `starts[i]`.
Variable `j` of `physical` becomes column `j`; a fixed variable, with
`lower[j] == upper[j]`, becomes its value. The tape takes the arrays of `expression`.
"""
function _RowTape(
    operators,
    expression,
    starts,
    physical,
    lower,
    upper,
    compute_nonlinear::Bool = true,
)
    n_phys = length(physical)
    max_vi = 0
    @inbounds for v in physical
        v.value > max_vi && (max_vi = v.value)
    end
    nodes = expression.nodes
    values = expression.values
    if max_vi > 0 && max_vi <= 2 * n_phys + 1024
        pos_arr = zeros(Int, max_vi)
        @inbounds for j in 1:n_phys
            pos_arr[physical[j].value] = j
        end
        @inbounds for k in eachindex(nodes)
            node = nodes[k]
            node.type == _NODE_MOI_VARIABLE || continue
            j = pos_arr[node.index]
            if lower[j] == upper[j]
                push!(values, lower[j])
                nodes[k] = _Node(_NODE_VALUE, length(values), node.parent)
            else
                nodes[k] = _Node(_NODE_VARIABLE, j, node.parent)
            end
        end
    else
        positions = Dict(variable => j for (j, variable) in pairs(physical))
        @inbounds for k in eachindex(nodes)
            node = nodes[k]
            node.type == _NODE_MOI_VARIABLE || continue
            j = positions[MOI.VariableIndex(node.index)]
            if lower[j] == upper[j]
                push!(values, lower[j])
                nodes[k] = _Node(_NODE_VALUE, length(values), node.parent)
            else
                nodes[k] = _Node(_NODE_VARIABLE, j, node.parent)
            end
        end
    end
    n_rows = length(starts)
    n_nodes = length(nodes)
    row_starts = Vector{Int}(undef, n_rows + 1)
    @inbounds for i in 1:n_rows
        row_starts[i] = starts[i]
    end
    row_starts[n_rows + 1] = n_nodes + 1
    child_counts = zeros(Int, n_nodes)
    widest = 0
    @inbounds for k in 1:n_nodes
        p = nodes[k].parent
        if p > 0
            c = child_counts[p] + 1
            child_counts[p] = c
            c > widest && (widest = c)
        end
    end
    child_starts = Vector{Int}(undef, n_nodes + 1)
    child_starts[1] = 1
    @inbounds for k in 1:n_nodes
        child_starts[k + 1] = child_starts[k] + child_counts[k]
    end
    children = Vector{Int}(undef, n_nodes - n_rows)
    next = Vector{Int}(undef, n_nodes)
    @inbounds for k in 1:n_nodes
        next[k] = child_starts[k]
    end
    @inbounds for k in 1:n_nodes
        p = nodes[k].parent
        p > 0 || continue
        dst = next[p]
        children[dst] = k
        next[p] = dst + 1
    end
    columns = Int[]
    sizehint!(columns, max(n_rows, n_nodes ÷ 2))
    seen = zeros(Int, n_phys)
    column_starts = Vector{Int}(undef, n_rows + 1)
    column_starts[1] = 1
    longest = 0
    max_row_cols = 0
    @inbounds for row in 1:n_rows
        len = row_starts[row + 1] - row_starts[row]
        len > longest && (longest = len)
        c_end = _append_columns!(columns, seen, nodes, row_starts, row)
        column_starts[row + 1] = c_end
        nc = c_end - column_starts[row]
        nc > max_row_cols && (max_row_cols = nc)
    end
    nonlinear =
        compute_nonlinear ?
        _tape_nonlinear(
            operators,
            nodes,
            values,
            row_starts,
            child_starts,
            children,
            column_starts,
            columns,
            n_phys,
            longest,
        ) : BitVector()
    _RowTape(
        operators,
        nodes,
        values,
        row_starts,
        child_starts,
        children,
        column_starts,
        columns,
        nonlinear,
        longest,
        widest,
        max_row_cols,
        _TapeWork(longest, widest, max_row_cols),
    )
end

"""
Mark each entry in `columns` as nonlinear (`true`) unless every occurrence of that
variable in its row lies strictly along an affine path of unary/binary `±`,
multiplication by variable-free subtrees, division by a variable-free denominator,
or `^1`.
"""
function _tape_nonlinear(
    operators,
    nodes,
    values,
    row_starts,
    child_starts,
    children,
    column_starts,
    columns,
    n_phys::Int,
    longest::Int,
)
    nonlinear = falses(length(columns))
    (isempty(columns) || longest == 0) && return nonlinear
    has_var = falses(longest)
    affine_path = falses(longest)
    nl_row_mark = zeros(Int, n_phys)
    u_ops = operators.univariate_operators
    n_uops = length(u_ops)
    @inbounds for r in 1:(length(row_starts) - 1)
        s1 = row_starts[r]
        s2 = row_starts[r + 1] - 1
        s1 > s2 && continue
        offset = s1 - 1
        for k in s2:-1:s1
            node = nodes[k]
            loc = k - offset
            if node.type == _NODE_VARIABLE
                has_var[loc] = true
            elseif node.type == _NODE_VALUE
                has_var[loc] = false
            else
                hv = false
                for c_idx in child_starts[k]:(child_starts[k + 1] - 1)
                    if has_var[children[c_idx] - offset]
                        hv = true
                        break
                    end
                end
                has_var[loc] = hv
            end
        end
        affine_path[1] = true
        for k in s1:s2
            loc = k - offset
            c1 = child_starts[k]
            c2 = child_starts[k + 1] - 1
            c1 > c2 && continue
            if !affine_path[loc] || !has_var[loc]
                ap = affine_path[loc]
                for c_idx in c1:c2
                    affine_path[children[c_idx] - offset] = ap
                end
                continue
            end
            node = nodes[k]
            if node.type == _NODE_CALL_UNIVARIATE
                op_id = node.index
                is_lin =
                    1 <= op_id <= n_uops && (u_ops[op_id] === :+ || u_ops[op_id] === :-)
                affine_path[children[c1] - offset] = is_lin
            elseif node.type == _NODE_CALL_MULTIVARIATE
                id = node.index
                if id == 1 || id == 2
                    for c_idx in c1:c2
                        affine_path[children[c_idx] - offset] = true
                    end
                elseif id == 3
                    var_children = 0
                    for c_idx in c1:c2
                        has_var[children[c_idx] - offset] && (var_children += 1)
                    end
                    is_lin = var_children <= 1
                    for c_idx in c1:c2
                        affine_path[children[c_idx] - offset] = is_lin
                    end
                elseif id == 4 && c2 == c1 + 1
                    c_base = children[c1]
                    c_exp = children[c2]
                    exp_node = nodes[c_exp]
                    is_pow1 = exp_node.type == _NODE_VALUE && values[exp_node.index] == 1.0
                    affine_path[c_base - offset] = is_pow1
                    affine_path[c_exp - offset] = false
                elseif id == 5 && c2 == c1 + 1
                    c_num = children[c1]
                    c_den = children[c2]
                    affine_path[c_num - offset] = !has_var[c_den - offset]
                    affine_path[c_den - offset] = false
                else
                    for c_idx in c1:c2
                        affine_path[children[c_idx] - offset] = false
                    end
                end
            else
                for c_idx in c1:c2
                    affine_path[children[c_idx] - offset] = false
                end
            end
        end
        for k in s1:s2
            node = nodes[k]
            if node.type == _NODE_VARIABLE && !affine_path[k - offset]
                nl_row_mark[node.index] = r
            end
        end
        for col_k in column_starts[r]:(column_starts[r + 1] - 1)
            nonlinear[col_k] = (nl_row_mark[columns[col_k]] == r)
        end
    end
    nonlinear
end

"Append the sorted variables of `row` to `columns`, and return the next start."
function _append_columns!(columns, seen, nodes, row_starts, row)
    first_idx = length(columns) + 1
    @inbounds for k in row_starts[row]:(row_starts[row + 1] - 1)
        node = nodes[k]
        if node.type == _NODE_VARIABLE && seen[node.index] != row
            seen[node.index] = row
            push!(columns, node.index)
        end
    end
    last_idx = length(columns)
    count = last_idx - first_idx + 1
    if count > 1
        if count <= 16
            @inbounds for i in (first_idx + 1):last_idx
                v = columns[i]
                j = i - 1
                while j >= first_idx && columns[j] > v
                    columns[j + 1] = columns[j]
                    j -= 1
                end
                columns[j + 1] = v
            end
        else
            sort!(view(columns, first_idx:last_idx))
        end
    end
    last_idx + 1
end

function _evaluate_tape_range!(
    residual,
    jacobian,
    tape::_RowTape,
    work::_TapeWork,
    x,
    rows,
    i1::Int,
    i2::Int,
    targets,
    positions,
)
    need_deriv = jacobian !== nothing
    current = 0
    try
        @inbounds for idx in i1:i2
            row = rows[idx]
            current = row
            value =
                need_deriv ? _forward!(tape, work, x, row) :
                _forward_value!(tape, work, x, row)
            _store_value!(residual, row, value - targets[row])
            need_deriv && _store_gradient!(jacobian, tape, work, row, positions)
        end
    catch err
        err isa DomainError || rethrow()
        throw(DomainError(err.val, "Row $current: $(err.msg)"))
    end
end

"""
Evaluate `rows` of `tape` at `x`. Write each value minus its target to
`residual`, and each derivative to its entry in `jacobian`: entry `k` of the
columns of the tape is `nonzeros(jacobian)[positions[k]]`. `nothing` skips an
output.
"""
function _evaluate_tape!(residual, jacobian, tape::_RowTape, x, rows, targets, positions)
    nrows = length(rows)
    nthreads = Threads.nthreads()
    can_thread =
        nrows >= 8192 &&
        nthreads > 1 &&
        isempty(tape.operators.registered_univariate_operators) &&
        isempty(tape.operators.registered_multivariate_operators)
    if !can_thread
        _evaluate_tape_range!(
            residual,
            jacobian,
            tape,
            tape.work,
            x,
            rows,
            1,
            nrows,
            targets,
            positions,
        )
        return nothing
    end
    nchunks = min(nthreads, cld(nrows, 4096))
    errors = Vector{Union{Nothing, DomainError}}(nothing, nchunks)
    tasks = Vector{Task}(undef, nchunks)
    chunk_size = cld(nrows, nchunks)
    for t in 1:nchunks
        i1 = (t - 1) * chunk_size + 1
        i2 = min(nrows, t * chunk_size)
        tasks[t] = Threads.@spawn begin
            local_work = _TapeWork(tape.longest, tape.widest, tape.max_row_cols)
            try
                _evaluate_tape_range!(
                    residual,
                    jacobian,
                    tape,
                    local_work,
                    x,
                    rows,
                    i1,
                    i2,
                    targets,
                    positions,
                )
            catch err
                err isa DomainError || rethrow()
                errors[t] = err
            end
        end
    end
    for t in 1:nchunks
        wait(tasks[t])
    end
    for t in 1:nchunks
        err = errors[t]
        err === nothing || throw(err)
    end
    nothing
end

_store_value!(::Nothing, row, value) = nothing
@inline _store_value!(residual, row, value) = (@inbounds residual[row] = value; nothing)

function _store_gradient!(jacobian, tape::_RowTape, work::_TapeWork, row::Int, positions)
    _reverse!(tape, work, row)
    c1 = @inbounds tape.column_starts[row]
    c2 = @inbounds tape.column_starts[row + 1] - 1
    ncols = c2 - c1 + 1
    ncols == 0 && return nothing
    cols = tape.columns
    row_grad = work.row_grad
    @inbounds for i in 1:ncols
        row_grad[i] = 0.0
    end
    s1 = @inbounds tape.starts[row]
    s2 = @inbounds tape.starts[row + 1] - 1
    offset = s1 - 1
    nodes = tape.nodes
    rev = work.reverse
    @inbounds if ncols <= 16
        for k in s1:s2
            node = nodes[k]
            node.type == _NODE_VARIABLE || continue
            v = node.index
            for i in 1:ncols
                if cols[c1 + i - 1] == v
                    row_grad[i] += rev[k - offset]
                    break
                end
            end
        end
    else
        for k in s1:s2
            node = nodes[k]
            node.type == _NODE_VARIABLE || continue
            v = node.index
            lo = 1
            hi = ncols
            while lo <= hi
                mid = (lo + hi) >>> 1
                cm = cols[c1 + mid - 1]
                if cm == v
                    row_grad[mid] += rev[k - offset]
                    break
                elseif cm < v
                    lo = mid + 1
                else
                    hi = mid - 1
                end
            end
        end
    end
    nzv = nonzeros(jacobian)
    @inbounds for i in 1:ncols
        nzv[positions[c1 + i - 1]] = row_grad[i]
    end
    nothing
end

"""
Return the value of `row` at `x` without computing partial derivatives.
"""
function _forward_value!(tape::_RowTape, work::_TapeWork, x, row::Int)
    s1 = @inbounds tape.starts[row]
    s2 = @inbounds tape.starts[row + 1] - 1
    offset = s1 - 1
    nodes = tape.nodes
    values = tape.values
    cstarts = tape.child_starts
    tchildren = tape.children
    f = work.forward
    @inbounds for k in s2:-1:s1
        node = nodes[k]
        c1 = cstarts[k]
        c2 = cstarts[k + 1] - 1
        f[k - offset] = if node.type == _NODE_VARIABLE
            x[node.index]
        elseif node.type == _NODE_VALUE
            values[node.index]
        elseif node.type == _NODE_CALL_MULTIVARIATE
            _multivariate_value!(tape, work, node.index, c1, c2, offset)
        elseif node.type == _NODE_CALL_UNIVARIATE
            convert(
                Float64,
                MOI.Nonlinear.eval_univariate_function(
                    tape.operators,
                    node.index,
                    f[tchildren[c1] - offset],
                ),
            )
        elseif node.type == _NODE_COMPARISON
            _comparison_value!(tape, work, node.index, c1, c2, offset)
        else
            @assert node.type == _NODE_LOGIC
            _logic_value!(tape, work, node.index, c1, offset)
        end
    end
    @inbounds f[1]
end

function _multivariate_value!(
    tape::_RowTape,
    work::_TapeWork,
    id::Int,
    c1::Int,
    c2::Int,
    offset::Int,
)
    f = work.forward
    tchildren = tape.children
    @inbounds if id == 1 # +
        total = 0.0
        for r in c1:c2
            total += f[tchildren[r] - offset]
        end
        total
    elseif id == 2 # -
        f[tchildren[c1] - offset] - f[tchildren[c2] - offset]
    elseif id == 3 # *
        product = 1.0
        for r in c1:c2
            product *= f[tchildren[r] - offset]
        end
        product
    elseif id == 4 # ^
        base = f[tchildren[c1] - offset]
        exponent = f[tchildren[c2] - offset]
        exponent == 2 ? base * base : exponent == 1 ? base : NaNMath.pow(base, exponent)
    elseif id == 5 # /
        f[tchildren[c1] - offset] * (1.0 / f[tchildren[c2] - offset])
    elseif id == 6 # ifelse
        c = tchildren[c1] - offset
        i = tchildren[c1 + 1] - offset
        j = tchildren[c1 + 2] - offset
        ifelse(f[c] == 1.0, f[i], f[j])
    else
        nargs = c2 - c1 + 1
        arguments = view(work.arguments, 1:nargs)
        for idx in 1:nargs
            arguments[idx] = f[tchildren[c1 + idx - 1] - offset]
        end
        operator = tape.operators.multivariate_operators[id]
        convert(
            Float64,
            MOI.Nonlinear.eval_multivariate_function(tape.operators, operator, arguments),
        )
    end
end

function _comparison_value!(
    tape::_RowTape,
    work::_TapeWork,
    id::Int,
    c1::Int,
    c2::Int,
    offset::Int,
)
    f = work.forward
    tchildren = tape.children
    operator = tape.operators.comparison_operators[id]
    ok = true
    @inbounds for r in c1:(c2 - 1)
        a = f[tchildren[r] - offset]
        b = f[tchildren[r + 1] - offset]
        if !MOI.Nonlinear.eval_comparison_function(tape.operators, operator, a, b)
            ok = false
            break
        end
    end
    Float64(ok)
end

function _logic_value!(tape::_RowTape, work::_TapeWork, id::Int, c1::Int, offset::Int)
    f = work.forward
    tchildren = tape.children
    i = @inbounds tchildren[c1] - offset
    j = @inbounds tchildren[c1 + 1] - offset
    operator = tape.operators.logic_operators[id]
    Float64(
        MOI.Nonlinear.eval_logic_function(
            tape.operators,
            operator,
            @inbounds(f[i]) == 1,
            @inbounds(f[j]) == 1,
        ),
    )
end

"""
Return the value of `row` at `x`, and store the derivative of each parent by each
child, as `MOI.Nonlinear.ReverseAD._forward_eval` does. The node type is a value,
so the loop branches on it instead of dispatching.
"""
function _forward!(tape::_RowTape, work::_TapeWork, x, row::Int)
    s1 = @inbounds tape.starts[row]
    s2 = @inbounds tape.starts[row + 1] - 1
    offset = s1 - 1
    nodes = tape.nodes
    values = tape.values
    cstarts = tape.child_starts
    tchildren = tape.children
    f = work.forward
    p = work.partials
    @inbounds for k in s2:-1:s1
        node = nodes[k]
        c1 = cstarts[k]
        c2 = cstarts[k + 1] - 1
        p[k - offset] = 0.0
        f[k - offset] = if node.type == _NODE_VARIABLE
            x[node.index]
        elseif node.type == _NODE_VALUE
            values[node.index]
        elseif node.type == _NODE_CALL_MULTIVARIATE
            _multivariate!(tape, work, node.index, c1, c2, offset)
        elseif node.type == _NODE_CALL_UNIVARIATE
            _univariate!(tape, work, node.index, tchildren[c1] - offset)
        elseif node.type == _NODE_COMPARISON
            _comparison!(tape, work, node.index, c1, c2, offset)
        else
            @assert node.type == _NODE_LOGIC
            _logic!(tape, work, node.index, c1, offset)
        end
    end
    @inbounds f[1]
end

function _univariate!(tape::_RowTape, work::_TapeWork, id::Int, i::Int)
    value, derivative = MOI.Nonlinear.eval_univariate_function_and_gradient(
        tape.operators,
        id,
        @inbounds(work.forward[i]),
    )
    @inbounds work.partials[i] = derivative
    convert(Float64, value)
end

"The operator `id` on children `c1:c2`, whose nodes count from `offset`."
function _multivariate!(
    tape::_RowTape,
    work::_TapeWork,
    id::Int,
    c1::Int,
    c2::Int,
    offset::Int,
)
    f, p = work.forward, work.partials
    tchildren = tape.children
    @inbounds if id == 1 # +
        total = 0.0
        for r in c1:c2
            idx = tchildren[r] - offset
            p[idx] = 1.0
            total += f[idx]
        end
        total
    elseif id == 2 # -
        i, j = tchildren[c1] - offset, tchildren[c2] - offset
        p[i], p[j] = 1.0, -1.0
        f[i] - f[j]
    elseif id == 3 # *
        product = 1.0
        for r in c1:c2
            product *= f[tchildren[r] - offset]
        end
        nargs = c2 - c1 + 1
        if nargs == 1
            p[tchildren[c1] - offset] = 1.0
        elseif nargs == 2
            i = tchildren[c1] - offset
            j = tchildren[c2] - offset
            p[i] = f[j]
            p[j] = f[i]
        elseif product == 0.0
            for r in c1:c2
                others = 1.0
                for s in c1:c2
                    s == r || (others *= f[tchildren[s] - offset])
                end
                p[tchildren[r] - offset] = others
            end
        else
            for r in c1:c2
                idx = tchildren[r] - offset
                p[idx] = product / f[idx]
            end
        end
        product
    elseif id == 4 # ^
        c_base = tchildren[c1]
        c_exp = tchildren[c2]
        i, j = c_base - offset, c_exp - offset
        base, exponent = f[i], f[j]
        value, pi =
            exponent == 2 ? (base * base, 2.0 * base) :
            exponent == 1 ? (base, 1.0) :
            (NaNMath.pow(base, exponent), exponent * NaNMath.pow(base, exponent - 1.0))
        p[i] = pi
        # Constant exponent nodes always get reverse = 0.0, so skip NaNMath.log(base).
        if tape.nodes[c_exp].type != _NODE_VALUE
            p[j] = value * NaNMath.log(base)
        end
        value
    elseif id == 5 # /
        i, j = tchildren[c1] - offset, tchildren[c2] - offset
        numerator, inverse = f[i], 1.0 / f[j]
        p[i], p[j] = inverse, -numerator * inverse * inverse
        numerator * inverse
    elseif id == 6 # ifelse
        c = tchildren[c1] - offset
        i = tchildren[c1 + 1] - offset
        j = tchildren[c1 + 2] - offset
        condition = f[c] == 1.0
        p[i], p[j] = Float64(condition), Float64(!condition)
        ifelse(condition, f[i], f[j])
    else
        _registered_multivariate!(tape, work, id, c1, c2, offset)
    end
end

function _registered_multivariate!(
    tape::_RowTape,
    work::_TapeWork,
    id::Int,
    c1::Int,
    c2::Int,
    offset::Int,
)
    nargs = c2 - c1 + 1
    arguments = view(work.arguments, 1:nargs)
    gradient = view(work.argument_gradient, 1:nargs)
    tchildren = tape.children
    f = work.forward
    p = work.partials
    @inbounds for idx in 1:nargs
        arguments[idx] = f[tchildren[c1 + idx - 1] - offset]
        gradient[idx] = 0.0
    end
    operator = tape.operators.multivariate_operators[id]
    value = MOI.Nonlinear.eval_multivariate_function(tape.operators, operator, arguments)
    MOI.Nonlinear.eval_multivariate_gradient(tape.operators, operator, gradient, arguments)
    @inbounds for idx in 1:nargs
        p[tchildren[c1 + idx - 1] - offset] = gradient[idx]
    end
    convert(Float64, value)
end

function _comparison!(
    tape::_RowTape,
    work::_TapeWork,
    id::Int,
    c1::Int,
    c2::Int,
    offset::Int,
)
    tchildren = tape.children
    p = work.partials
    @inbounds for r in c1:c2
        p[tchildren[r] - offset] = 0.0
    end
    _comparison_value!(tape, work, id, c1, c2, offset)
end

function _logic!(tape::_RowTape, work::_TapeWork, id::Int, c1::Int, offset::Int)
    tchildren = tape.children
    @inbounds begin
        work.partials[tchildren[c1] - offset] = 0.0
        work.partials[tchildren[c1 + 1] - offset] = 0.0
    end
    _logic_value!(tape, work, id, c1, offset)
end

"""
Store the derivative of `row` by each of its nodes, as
`MOI.Nonlinear.ReverseAD._reverse_eval` does. A value, comparison or logic node
gets zero, as MOI's evaluator keeps from its start.
"""
function _reverse!(tape::_RowTape, work::_TapeWork, row::Int)
    s1 = @inbounds tape.starts[row]
    s2 = @inbounds tape.starts[row + 1] - 1
    offset = s1 - 1
    nodes = tape.nodes
    rev = work.reverse
    partials = work.partials
    @inbounds rev[1] = 1.0
    @inbounds for k in (s1 + 1):s2
        node = nodes[k]
        parent = rev[node.parent - offset]
        partial = partials[k - offset]
        rev[k - offset] =
            node.type == _NODE_VALUE ||
            node.type == _NODE_COMPARISON ||
            node.type == _NODE_LOGIC ? 0.0 :
            ifelse(parent == 0.0 && !isfinite(partial), parent, parent * partial)
    end
    nothing
end
