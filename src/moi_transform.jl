function _moi_bound!(lower, upper, i, set::MOI.EqualTo{Float64})
    lower[i] <= set.value <= upper[i] ||
        throw(ArgumentError("fixed variable $i violates its bounds"))
    lower[i] = upper[i] = set.value
end

function _moi_bound!(lower, upper, i, set::MOI.GreaterThan{Float64})
    lower[i] = max(lower[i], set.lower)
end

function _moi_bound!(lower, upper, i, set::MOI.LessThan{Float64})
    upper[i] = min(upper[i], set.upper)
end

function _moi_bound!(lower, upper, i, set::MOI.Interval{Float64})
    lower[i] = max(lower[i], set.lower)
    upper[i] = min(upper[i], set.upper)
end

function _moi_bound!(lower, upper, i, set)
    throw(MOI.UnsupportedConstraint{MOI.VariableIndex, typeof(set)}())
end

_substitute_fixed(value::Real, fixed) = value
_substitute_fixed(variable::MOI.VariableIndex, fixed) = get(fixed, variable, variable)
function _substitute_fixed(f::MOI.ScalarNonlinearFunction, fixed)
    MOI.ScalarNonlinearFunction(
        f.head,
        Any[_substitute_fixed(arg, fixed) for arg in f.args],
    )
end
function _substitute_fixed(
    f::Union{MOI.ScalarAffineFunction{Float64}, MOI.ScalarQuadraticFunction{Float64}},
    fixed,
)
    _substitute_fixed(convert(MOI.ScalarNonlinearFunction, f), fixed)
end

const _MOI_FUNCTIONS = Union{
    MOI.ScalarAffineFunction{Float64},
    MOI.ScalarQuadraticFunction{Float64},
    MOI.ScalarNonlinearFunction,
}

const _MOI_INEQUALITIES =
    Union{MOI.GreaterThan{Float64}, MOI.LessThan{Float64}, MOI.Interval{Float64}}

function _moi_equation!(rows, bounds, f, set)
    throw(MOI.UnsupportedConstraint{typeof(f), typeof(set)}())
end

function _moi_equation!(rows, bounds, f::_MOI_FUNCTIONS, set::MOI.EqualTo{Float64})
    (convert(MOI.ScalarNonlinearFunction, f), set.value)
end

# An inequality row equates its function with a slack variable in the bounds of the row.
function _moi_equation!(rows, bounds, f::_MOI_FUNCTIONS, set::_MOI_INEQUALITIES)
    slack = MOI.VariableIndex(rows.first_slack + length(rows.slacks))
    push!(rows.slacks, slack)
    push!(rows.slack_rows, length(rows.targets) + 1)
    push!(bounds.lower, -Inf)
    push!(bounds.upper, Inf)
    _moi_bound!(bounds.lower, bounds.upper, length(bounds.lower), set)
    (
        MOI.ScalarNonlinearFunction(
            :-,
            Any[convert(MOI.ScalarNonlinearFunction, f), slack],
        ),
        0.0,
    )
end

function _moi_objective(f::Union{MOI.VariableIndex, _MOI_FUNCTIONS})
    convert(MOI.ScalarNonlinearFunction, f)
end
_moi_objective(f) = throw(MOI.UnsupportedAttribute(MOI.ObjectiveFunction{typeof(f)}()))

_is_var_free_moi(::Real) = true
_is_var_free_moi(::MOI.VariableIndex) = false
_is_var_free_moi(f::MOI.ScalarNonlinearFunction) = all(_is_var_free_moi, f.args)

_is_affine_moi_expr(::Union{Real, MOI.VariableIndex}) = true
function _is_affine_moi_expr(f::MOI.ScalarNonlinearFunction)
    _is_var_free_moi(f) && return true
    (f.head === :+ || f.head === :-) && return all(_is_affine_moi_expr, f.args)
    if f.head === :*
        var_arg = nothing
        for arg in f.args
            if !_is_var_free_moi(arg)
                var_arg === nothing || return false
                var_arg = arg
            end
        end
        return var_arg === nothing || _is_affine_moi_expr(var_arg)
    end
    if f.head === :/ && length(f.args) == 2
        return _is_var_free_moi(f.args[2]) && _is_affine_moi_expr(f.args[1])
    end
    if f.head === :^ && length(f.args) == 2 && f.args[2] isa Real
        f.args[2] == 0 && return true
        f.args[2] == 1 && return _is_affine_moi_expr(f.args[1])
    end
    false
end

function _transform_moi_model(model)
    attributes = MOI.get(model, MOI.ListOfModelAttributesSet())
    foreach(_check_moi_model_attribute, attributes)
    variables = MOI.get(model, MOI.ListOfVariableIndices())
    sense = MOI.get(model, MOI.ObjectiveSense())
    bounds = (;
        positions = Dict(variable => i for (i, variable) in pairs(variables)),
        lower = fill(-Inf, length(variables)),
        upper = fill(Inf, length(variables)),
    )
    nonlinear = MOI.Nonlinear.Model()
    foreach(attribute -> _register_moi_operator!(nonlinear, model, attribute), attributes)
    # MOI parses each row onto one tape. A model with an objective also keeps the
    # rows for the Hessian products of MOI's evaluator. Slack variables follow the
    # variables of the model, with the next indices.
    constraint_types = MOI.get(model, MOI.ListOfConstraintTypesPresent())
    est_rows = 0
    for (F, S) in constraint_types
        F === MOI.VariableIndex && continue
        est_rows += MOI.get(model, MOI.NumberOfConstraints{F, S}())
    end
    tape_expr = MOI.Nonlinear.Expression()
    sizehint!(tape_expr.nodes, 6 * est_rows)
    sizehint!(tape_expr.values, 2 * est_rows)
    row_starts_init = Int[]
    sizehint!(row_starts_init, est_rows)
    row_targets_init = Float64[]
    sizehint!(row_targets_init, est_rows)
    row_indices_init = Dict{MOI.ConstraintIndex, Int}()
    sizehint!(row_indices_init, est_rows)
    rows = (;
        nonlinear,
        tape = tape_expr,
        starts = row_starts_init,
        targets = row_targets_init,
        equations = sense == MOI.FEASIBILITY_SENSE ? nothing :
                    MOI.ScalarNonlinearFunction[],
        indices = row_indices_init,
        slacks = MOI.VariableIndex[],
        slack_rows = Int[],
        first_slack = maximum(variable -> variable.value, variables; init = 0) + 1,
    )
    for (F, S) in constraint_types
        foreach(MOI.get(model, MOI.ListOfConstraintIndices{F, S}())) do index
            f = MOI.get(model, MOI.ConstraintFunction(), index)
            set = MOI.get(model, MOI.ConstraintSet(), index)
            _collect_moi_row!(rows, bounds, index, f, set)
        end
    end
    (; lower, upper) = bounds
    targets = rows.targets
    physical = [variables; rows.slacks]
    free = findall(lower .!= upper)
    fixed = Dict(physical[i] => lower[i] for i in findall(lower .== upper))
    start = copy(lower)
    for i in filter(<=(length(variables)), free)
        value = MOI.get(model, MOI.VariablePrimalStart(), variables[i])
        value === nothing &&
            throw(ArgumentError("missing start for free variable $(variables[i])"))
        start[i] = value
    end
    slack_positions = length(variables) .+ eachindex(rows.slacks)
    start[slack_positions] .= 0.0

    tape = _RowTape(
        nonlinear.operators,
        rows.tape,
        rows.starts,
        physical,
        lower,
        upper,
        sense != MOI.FEASIBILITY_SENSE,
    )
    free_positions = zeros(Int, length(physical))
    free_positions[free] = eachindex(free)
    # Single-pass O(nnz) counting-sort CSC construction of `order` and `positions`
    # directly from the row-major `tape.columns` / `tape.column_starts`.
    n_free = length(free)
    n_rows = length(targets)
    n_nz = length(tape.columns)
    counts = zeros(Int, n_free)
    t_cols = tape.columns
    @inbounds for k in 1:n_nz
        counts[free_positions[t_cols[k]]] += 1
    end
    colptr = Vector{Int}(undef, n_free + 1)
    colptr[1] = 1
    @inbounds for j in 1:n_free
        colptr[j + 1] = colptr[j] + counts[j]
    end
    next_pos = copy(colptr)
    rowval = Vector{Int}(undef, n_nz)
    order_nz = Vector{Int}(undef, n_nz)
    positions = Vector{Int}(undef, n_nz)
    cstarts = tape.column_starts
    @inbounds for r in 1:n_rows
        for k in cstarts[r]:(cstarts[r + 1] - 1)
            j = free_positions[t_cols[k]]
            dst = next_pos[j]
            next_pos[j] = dst + 1
            rowval[dst] = r
            order_nz[dst] = k
            positions[k] = dst
        end
    end
    order = SparseMatrixCSC(n_rows, n_free, colptr, rowval, order_nz)
    nonlinear_entries = isempty(tape.nonlinear) ? BitVector() : tape.nonlinear[order_nz]
    residual! = function (output, x)
        _evaluate_tape!(output, nothing, tape, x, eachindex(targets), targets, positions)
        nothing
    end
    jacobian! = function (jacobian, x)
        _evaluate_tape!(nothing, jacobian, tape, x, eachindex(targets), targets, positions)
        nothing
    end
    evaluate_rows! = function (residual, jacobian, x, selected_rows)
        _evaluate_tape!(residual, jacobian, tape, x, selected_rows, targets, positions)
        nothing
    end
    start[slack_positions] .= _slack_start(
        residual!,
        length(targets),
        start,
        rows.slack_rows,
        lower[slack_positions],
        upper[slack_positions],
    )
    arguments = (;
        lower_bounds = lower,
        upper_bounds = upper,
        free_variables = free,
        evaluate_rows! = evaluate_rows!,
        nonlinear_entries = nonlinear_entries,
    )
    sign = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    system =
        sense == MOI.FEASIBILITY_SENSE ?
        SquareSystem(residual!, jacobian!, order; arguments...) :
        _moi_optimization_system(
            model,
            attributes,
            physical,
            fixed,
            sign,
            residual!,
            jacobian!,
            order,
            rows,
            arguments,
        )
    (;
        system,
        start,
        positions = bounds.positions,
        rows = rows.indices,
        fixed = lower .== upper,
        sign,
    )
end

"""
Cached Hessian-of-the-Lagrangian vector product for MOI evaluators. Lazily initializes
`:Hess` on the first call and reuses the evaluated sparse Hessian triplets while
`(x, y)` or `(x, σ)` is unchanged, turning repeated CG and reduced-Hessian products at
a point into sparse triplet matvecs. Falls back to `:HessVec` if `:Hess` is unavailable.
"""
mutable struct _MoiHessianProduct{RE, OE}
    row_evaluator::RE
    evaluator::OE
    sign::Float64
    work::Vector{Float64}
    mode::Int
    r_i::Vector{Int}
    r_j::Vector{Int}
    r_vals::Vector{Float64}
    o_i::Vector{Int}
    o_j::Vector{Int}
    o_vals::Vector{Float64}
    last_rx::Vector{Float64}
    last_y::Vector{Float64}
    r_valid::Bool
    last_ox::Vector{Float64}
    last_sigma::Float64
    o_valid::Bool
end

function _MoiHessianProduct(
    row_evaluator::RE,
    evaluator::OE,
    sign::Float64,
    n::Int,
) where {RE, OE}
    _MoiHessianProduct{RE, OE}(
        row_evaluator,
        evaluator,
        sign,
        zeros(n),
        0,
        Int[],
        Int[],
        Float64[],
        Int[],
        Int[],
        Float64[],
        Float64[],
        Float64[],
        false,
        Float64[],
        NaN,
        false,
    )
end

function _init_moi_hessian!(hp::_MoiHessianProduct)
    try
        if :Hess in MOI.features_available(hp.row_evaluator) &&
           :Hess in MOI.features_available(hp.evaluator)
            MOI.initialize(hp.row_evaluator, [:Hess])
            MOI.initialize(hp.evaluator, [:Grad, :Hess])
            r_struct = MOI.hessian_lagrangian_structure(hp.row_evaluator)
            o_struct = MOI.hessian_lagrangian_structure(hp.evaluator)
            # Only cache the explicit sparse Hessian when it is genuinely sparse;
            # dense Hessians (e.g. all-pairs objectives) are faster via :HessVec.
            if length(r_struct) + length(o_struct) <= max(30 * length(hp.work), 50_000)
                hp.r_i = Int[p[1] for p in r_struct]
                hp.r_j = Int[p[2] for p in r_struct]
                hp.r_vals = Vector{Float64}(undef, length(r_struct))
                hp.o_i = Int[p[1] for p in o_struct]
                hp.o_j = Int[p[2] for p in o_struct]
                hp.o_vals = Vector{Float64}(undef, length(o_struct))
                hp.mode = 1
                return nothing
            end
        end
    catch
    end
    MOI.initialize(hp.row_evaluator, [:HessVec])
    MOI.initialize(hp.evaluator, [:Grad, :HessVec])
    hp.mode = 2
    nothing
end

function _accumulate_sym_triplets!(
    h::AbstractVector{Float64},
    v::AbstractVector{Float64},
    rows::Vector{Int},
    cols::Vector{Int},
    vals::Vector{Float64},
)
    @inbounds for k in eachindex(vals)
        i = rows[k]
        j = cols[k]
        val = vals[k]
        h[i] += val * v[j]
        i != j && (h[j] += val * v[i])
    end
    nothing
end

function _eval_moi_hessian_values!(hp::_MoiHessianProduct, x, σ, y)
    if !isempty(hp.r_vals) && (!hp.r_valid || hp.last_rx != x || hp.last_y != y)
        hp.r_valid = false
        MOI.eval_hessian_lagrangian(hp.row_evaluator, hp.r_vals, x, 0.0, y)
        resize!(hp.last_rx, length(x))
        copyto!(hp.last_rx, x)
        resize!(hp.last_y, length(y))
        copyto!(hp.last_y, y)
        hp.r_valid = true
    end
    if σ != 0.0 &&
       !isempty(hp.o_vals) &&
       (!hp.o_valid || hp.last_ox != x || hp.last_sigma != σ)
        hp.o_valid = false
        MOI.eval_hessian_lagrangian(hp.evaluator, hp.o_vals, x, hp.sign * σ, Float64[])
        resize!(hp.last_ox, length(x))
        copyto!(hp.last_ox, x)
        hp.last_sigma = σ
        hp.o_valid = true
    end
    nothing
end

function (hp::_MoiHessianProduct)(h, x, σ, y, v)
    if hp.mode == 3
        fill!(h, 0.0)
        return nothing
    end
    hp.mode == 0 && _init_moi_hessian!(hp)
    if hp.mode == 2
        MOI.eval_hessian_lagrangian_product(hp.row_evaluator, h, x, v, 0.0, y)
        MOI.eval_hessian_lagrangian_product(
            hp.evaluator,
            hp.work,
            x,
            v,
            hp.sign * σ,
            Float64[],
        )
        h .+= hp.work
        return nothing
    end
    _eval_moi_hessian_values!(hp, x, σ, y)
    fill!(h, 0.0)
    isempty(hp.r_vals) || _accumulate_sym_triplets!(h, v, hp.r_i, hp.r_j, hp.r_vals)
    if σ != 0.0 && !isempty(hp.o_vals)
        _accumulate_sym_triplets!(h, v, hp.o_i, hp.o_j, hp.o_vals)
    end
    nothing
end

_has_direct_hessian_structure(::_MoiHessianProduct) = true

function _sparse_hessian_triplets(
    hp::_MoiHessianProduct,
    x,
    σ,
    y,
    free::Vector{Int},
    in_F::BitVector,
    forbidden_phys::Union{Nothing, BitVector} = nothing,
)
    hp.mode == 3 && return nothing
    hp.mode == 0 && _init_moi_hessian!(hp)
    hp.mode == 1 || return nothing
    try
        _eval_moi_hessian_values!(hp, x, σ, y)
    catch err
        err isa DomainError || rethrow()
        return nothing
    end
    phys_to_free = zeros(Int, length(hp.work))
    @inbounds for k in eachindex(free)
        in_F[k] && (phys_to_free[free[k]] = k)
    end
    out_r = Int[]
    out_c = Int[]
    out_v = Float64[]
    @inbounds for k in eachindex(hp.r_vals)
        val = hp.r_vals[k]
        isfinite(val) || return nothing
        val == 0.0 && continue
        i1 = hp.r_i[k]
        i2 = hp.r_j[k]
        if forbidden_phys !== nothing && (forbidden_phys[i1] || forbidden_phys[i2])
            return nothing
        end
        jf1 = phys_to_free[i1]
        jf2 = phys_to_free[i2]
        (jf1 > 0 && jf2 > 0) || continue
        push!(out_r, max(jf1, jf2))
        push!(out_c, min(jf1, jf2))
        push!(out_v, val)
    end
    if σ != 0.0
        @inbounds for k in eachindex(hp.o_vals)
            val = hp.o_vals[k]
            isfinite(val) || return nothing
            val == 0.0 && continue
            i1 = hp.o_i[k]
            i2 = hp.o_j[k]
            if forbidden_phys !== nothing && (forbidden_phys[i1] || forbidden_phys[i2])
                return nothing
            end
            jf1 = phys_to_free[i1]
            jf2 = phys_to_free[i2]
            (jf1 > 0 && jf2 > 0) || continue
            push!(out_r, max(jf1, jf2))
            push!(out_c, min(jf1, jf2))
            push!(out_v, val)
        end
    end
    out_r, out_c, out_v
end

"""
Return the `OptimizationSystem` that minimizes `sign` times the objective of `model`.
The tape evaluates the rows. For the Hessian products of the Lagrangian, MOI's
evaluator takes the `equations` and `targets` of `rows`, and the objective has its
own evaluator: MOI evaluates the objective of an evaluator with its rows, so an
objective outside its domain would reject valid rows.
"""
function _moi_optimization_system(
    model,
    attributes,
    physical,
    fixed,
    sign,
    residual!,
    jacobian!,
    order,
    rows,
    arguments,
)
    F = MOI.get(model, MOI.ObjectiveFunctionType())
    obj_expr =
        _substitute_fixed(_moi_objective(MOI.get(model, MOI.ObjectiveFunction{F}())), fixed)
    linear_obj = _is_affine_moi_expr(obj_expr)
    nonlinear = MOI.Nonlinear.Model()
    foreach(attribute -> _register_moi_operator!(nonlinear, model, attribute), attributes)
    MOI.Nonlinear.set_objective(nonlinear, obj_expr)
    evaluator =
        MOI.Nonlinear.Evaluator(nonlinear, MOI.Nonlinear.SparseReverseMode(), physical)
    MOI.initialize(evaluator, [:Grad])
    pure_lp = linear_obj && !any(arguments.nonlinear_entries)
    row_model = MOI.Nonlinear.Model()
    if !pure_lp
        foreach(
            attribute -> _register_moi_operator!(row_model, model, attribute),
            attributes,
        )
        foreach(rows.equations, rows.targets) do expression, target
            MOI.Nonlinear.add_constraint(
                row_model,
                _substitute_fixed(expression, fixed),
                MOI.EqualTo(target),
            )
        end
    end
    row_evaluator =
        MOI.Nonlinear.Evaluator(row_model, MOI.Nonlinear.SparseReverseMode(), physical)
    hessian_product! = _MoiHessianProduct(row_evaluator, evaluator, sign, length(physical))
    pure_lp && (hessian_product!.mode = 3)
    OptimizationSystem(
        residual!,
        jacobian!,
        order,
        x -> sign * MOI.eval_objective(evaluator, x),
        function (gradient, x)
            MOI.eval_objective_gradient(evaluator, gradient, x)
            gradient .*= sign
            nothing
        end;
        arguments...,
        hessian_product! = hessian_product!,
        linear_objective = linear_obj,
    )
end

_check_moi_model_attribute(::MOI.AbstractModelAttribute) = nothing
function _check_moi_model_attribute(attribute::MOI.NLPBlock)
    throw(MOI.UnsupportedAttribute(attribute, "use scalar nonlinear rows"))
end

_register_moi_operator!(nonlinear, model, ::MOI.AbstractModelAttribute) = nothing
function _register_moi_operator!(nonlinear, model, attribute::MOI.UserDefinedFunction)
    MOI.Nonlinear.register_operator(
        nonlinear,
        attribute.name,
        attribute.arity,
        MOI.get(model, attribute)...,
    )
end

function _collect_moi_row!(rows, bounds, index, variable::MOI.VariableIndex, set)
    _moi_bound!(bounds.lower, bounds.upper, bounds.positions[variable], set)
end
function _collect_moi_row!(rows, bounds, index, f, set)
    expression, target = _moi_equation!(rows, bounds, f, set)
    push!(rows.starts, length(rows.tape.nodes) + 1)
    MOI.Nonlinear.parse_expression(rows.nonlinear, rows.tape, expression, -1)
    push!(rows.targets, target)
    _keep_equation!(rows.equations, expression)
    rows.indices[index] = length(rows.targets)
end

_keep_equation!(::Nothing, expression) = nothing
_keep_equation!(equations, expression) = push!(equations, expression)

"""
Return the starts of the slack variables of `rows`, whose bounds are `lower` and
`upper`. `residual!` writes the residuals of all `row_count` rows. Each start is
the residual of its row at `point`, where the slacks are zero, projected on the
bounds. The projection chooses the start of a new variable; it hides no error.
When a row cannot be evaluated, the start is invalid anyway, and the slack starts
at its bound point nearest to zero. Without slacks, the rows need no evaluation.
"""
function _slack_start(residual!, row_count, point, rows, lower, upper)
    isempty(rows) && return Float64[]
    residual = fill(NaN, row_count)
    try
        residual!(residual, point)
    catch err
        err isa DomainError || rethrow()
        fill!(residual, NaN)
    end
    activity = residual[rows]
    clamp.(ifelse.(isfinite.(activity), activity, 0.0), lower, upper)
end
